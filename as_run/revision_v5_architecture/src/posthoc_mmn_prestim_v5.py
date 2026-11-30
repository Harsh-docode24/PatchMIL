"""POST HOC (RECONSTRUCTION_PROTOCOL.md, Addendum 5, item 3; declared 22 Nov 2026 before this file existed).

Pre-stimulus control for the event-related baseline of the auditory (MMN) dataset.  Four feature sets, each the mean
amplitude in the baseline's 9 scalp regions x eight 50-ms windows:
  POST-bag       +50..+450 ms after the target trigger, from the cached bags (= the predeclared baseline, 0.766)
  PRE-bag        -450..-50 ms, from the same cached bags (filter and z-score span the target)
  PRE-separate   -450..-50 ms, from raw samples [t - 8.5 s, t) only (odd reflection at the end before the same FIR
                 filter; detrend inside [t - 2, t); channel z-score over [t - 8, t) only)
  POST-separate  +50..+450 ms, from raw samples [t, t + 2.5 s) only (odd reflection at the start; detrend and
                 channel z-score inside [t, t + 2))
Classifier, folds and score exactly as for the predeclared baseline (src/controls_v5.py: training-part
standardisation, class-balanced L2 logistic regression, C = 45/72, six frozen folds; usual AUROC of Part M4).
Intervals: 10,000 resamples of participants, numpy.random.default_rng([20261122, 5, j]).

Nothing here changes a frozen file or score.  Run (never writes bytecode into the study folder):
  PYTHONDONTWRITEBYTECODE=1 python -B src/posthoc_mmn_prestim_v5.py [workers]
Output: results/posthoc_20261122/mmn_prestim_control.{txt,json}, mmn_prestim_predictions.csv, mmn_prestim_features.npz
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.linear_model import LogisticRegression

SRC = Path(__file__).resolve().parent
V5 = SRC.parent
sys.path.insert(0, str(SRC))
import data_mmn as DM                     # noqa: E402  (loader of the frozen bags)
import mmn_bags as MB                     # noqa: E402  (FIR, channel order, channel flags, constants: read only)

OUT = V5 / 'results' / 'posthoc_20261122'
RAW_ROOTS = [MB.MMN, Path('/media/shailendra-yadav/DATA/IIT Roorkee/IIT Roorkee/Dataset/MMN Data')]
SF, DECIM = 1024, 8
N_PRE = int(round(8.5 * SF))              # raw samples from the start of the read window to the target trigger
N_REFLECT = int(round(0.5 * SF))          # 0.5 s of odd reflection (the bag path uses 0.5-s margins)
N_POST = int(round(2.5 * SF))
TARGET = 4 * 256                          # sample of the target trigger on the 128-Hz grid of the bags
POST_WINS = [(TARGET + int(round((0.05 + 0.05 * k) * 128)), TARGET + int(round((0.10 + 0.05 * k) * 128))) for k in range(8)]
PRE_WINS = [(TARGET + int(round((-0.45 + 0.05 * k) * 128)), TARGET + int(round((-0.40 + 0.05 * k) * 128))) for k in range(8)]
SETS = ['POST-bag', 'PRE-bag', 'PRE-separate', 'POST-separate']
N_BOOT = 10000


def regions():
    """The 9 regions of the predeclared baseline (controls_v5.mmn_regions): tertiles of x and y of the BioSemi-64 montage."""
    import mne
    pos = mne.channels.make_standard_montage('biosemi64').get_positions()['ch_pos']
    xy = np.array([pos[c] for c in MB.BIOSEMI64])
    ap = np.digitize(xy[:, 1], np.quantile(xy[:, 1], [1 / 3, 2 / 3]))
    lr = np.digitize(xy[:, 0], np.quantile(xy[:, 0], [1 / 3, 2 / 3]))
    return ap * 3 + lr


def region_window_means(x, bad, reg, wins, offset):
    """x: (bags, 64, samples) with flagged channels as NaN -> (bags, 9, 8); wins are on the bag grid, offset = first bag sample of x."""
    x = x.astype(np.float32).copy()
    x[bad] = np.nan
    return np.stack([np.stack([np.nanmean(x[:, reg == r, a - offset:b - offset], axis=(1, 2)) for a, b in wins], axis=1) for r in range(9)], axis=1)


def finish(x, bad, n_inst):
    """Linear detrend inside each 2-s instance, channel z-score over the given samples, flagged or flat channels zeroed (as mmn_bags.one)."""
    x = signal.detrend(x.reshape(64, n_inst, 256), axis=2, type='linear').reshape(64, -1)
    sd = x.std(axis=1)
    flat = ~(sd > 1e-9)
    x = (x - x.mean(axis=1, keepdims=True)) / np.where(flat, 1.0, sd)[:, None]
    x[bad | flat] = 0.0
    return x


def one_recording(job):
    """PRE-separate and POST-separate segments of one recording; never mixes samples from the two sides of a target."""
    import mne
    person, task, path, t, labels = job
    raw = mne.io.read_raw_bdf(path, preload=False, verbose='ERROR')
    assert float(raw.info['sfreq']) == SF and raw.ch_names[:64] == MB.BIOSEMI64
    ev = mne.find_events(raw, stim_channel='Status', shortest_event=1, mask=0xFFFF, mask_type='and', consecutive=True, initial_event=True, verbose='ERROR')
    code_at = dict(zip(ev[:, 0].tolist(), ev[:, 2].tolist()))
    x_all = raw.get_data(picks=np.arange(64)) * 1e6
    bad = MB.channel_flags(x_all)
    assert np.array_equal(bad, np.load(DM.CACHE / f'{person}_{task}_bad.npy')), 'channel flags differ from the cache'
    pre, post = [], []
    for tt, lab in zip(t, labels):
        start = int(round((tt - 8.5) * SF))
        trig = start + N_PRE
        assert code_at.get(trig) == (1 if lab == 1 else 10), f'{person} {task}: no target trigger at sample {trig} (found {code_at.get(trig)})'
        # ---- before the target: raw samples [start, trig) only
        s = x_all[:, start:trig].copy()
        assert s.shape[1] == N_PRE
        s -= s[~bad].mean(axis=0, keepdims=True)
        s -= s.mean(axis=1, keepdims=True)
        ext = 2 * s[:, -1:] - s[:, -2:-(N_REFLECT + 2):-1]                       # odd reflection of the last 0.5 s
        y = signal.fftconvolve(np.concatenate([s, ext], axis=1), MB.FIR[None, :], mode='same', axes=1)
        y = y[:, N_REFLECT:N_PRE:DECIM]                                          # [t - 8, t) on the bag grid
        assert y.shape[1] == TARGET
        pre.append(finish(y, bad, 4).astype(np.float32))
        # ---- from the target onwards: raw samples [trig, trig + 2.5 s) only
        s = x_all[:, trig:trig + N_POST].copy()
        assert s.shape[1] == N_POST
        s -= s[~bad].mean(axis=0, keepdims=True)
        s -= s.mean(axis=1, keepdims=True)
        ext = 2 * s[:, :1] - s[:, N_REFLECT:0:-1]                                # odd reflection of the first 0.5 s
        y = signal.fftconvolve(np.concatenate([ext, s], axis=1), MB.FIR[None, :], mode='same', axes=1)
        y = y[:, N_REFLECT:N_REFLECT + 2 * SF:DECIM]                             # [t, t + 2) on the bag grid
        assert y.shape[1] == 256
        post.append(finish(y, bad, 1).astype(np.float32))
    return person, task, np.stack(pre), np.stack(post), bad


def fit_predict(F, ds, folds):
    """controls_v5.fit_predict with scale=True, copied (training-part standardisation; class-balanced L2 logistic regression)."""
    logit = np.full(len(ds['y']), np.nan)
    for f in folds:
        tr, te = np.isin(ds['unit'], f['train']), np.isin(ds['unit'], f['assessment'])
        X = F.astype(float).copy()
        mu, sd = np.nanmean(X[tr], axis=0), np.nanstd(X[tr], axis=0)
        X = (X - mu) / np.where(sd > 0, sd, 1.0)
        X[~np.isfinite(X)] = 0.0
        clf = LogisticRegression(C=45.0 / X.shape[1], class_weight='balanced', max_iter=5000).fit(X[tr], ds['y'][tr])
        logit[te] = clf.decision_function(X[te])
    assert np.isfinite(logit).all()
    return logit


def auc(s, y):
    p, n = s[y == 1], s[y == 0]
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def usual(logit, ds):
    """Usual AUROC of Part M4: inside participant x recording cells with >= 4 bags of each class, mean over a participant's
    recordings; returns the per-participant values (sorted participants) and the per-recording-type means."""
    d = pd.DataFrame(dict(u=ds['unit'], task=ds['task'], y=ds['y'].astype(int), s=logit))
    rows = [dict(u=u, task=k, a=auc(g.s.to_numpy(), g.y.to_numpy())) for (u, k), g in d.groupby(['u', 'task'])
            if (g.y == 1).sum() >= 4 and (g.y == 0).sum() >= 4]
    c = pd.DataFrame(rows)
    return c.groupby('u').a.mean().sort_index(), c.groupby('task').a.mean()


def interval(v, j):
    rng = np.random.default_rng([20261122, 5, j])
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    return [float(q) for q in np.percentile(v[idx].mean(axis=1), [2.5, 97.5])]


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    root = next(r for r in RAW_ROOTS if r.exists())
    cfg = json.loads((V5 / 'RUN_MATRIX_MMN.json').read_text())
    folds = cfg['splits']['mmn']
    ds = DM.load()
    man = ds['table']
    reg = regions()
    xb = ds['X']                                                                 # cached bags (flagged channels zeroed by the loader)
    F = {'POST-bag': region_window_means(xb, ds['bad'], reg, POST_WINS, 0).reshape(len(man), 72),
         'PRE-bag': region_window_means(xb, ds['bad'], reg, PRE_WINS, 0).reshape(len(man), 72)}
    jobs = []
    for (person, task), g in man.groupby(['person', 'task'], sort=False):
        hits = sorted((root / person).glob(f'*_task-{task}_run-001.bdf'))
        assert len(hits) == 1, (person, task, hits)
        g = g.sort_values('bag_row')
        jobs.append((person, task, str(hits[0]), g.t.to_numpy(), g.label.to_numpy()))
    pre = np.empty((len(man), 64, TARGET), np.float32)
    post = np.empty((len(man), 64, 256), np.float32)
    with Pool(workers) as pool:
        for person, task, a, b, bad in pool.imap_unordered(one_recording, jobs):
            at = man.index[(man.person == person) & (man.task == task)].to_numpy()
            at = at[np.argsort(man.bag_row.to_numpy()[at])]
            pre[at], post[at] = a, b
            assert np.array_equal(ds['bad'][at], np.broadcast_to(bad, (len(at), 64)))
            print(person, task, len(at), 'bags', f'{time.time() - t0:.0f} s', flush=True)
    F['PRE-separate'] = region_window_means(pre, ds['bad'], reg, PRE_WINS, 0).reshape(len(man), 72)
    F['POST-separate'] = region_window_means(post, ds['bad'], reg, POST_WINS, TARGET).reshape(len(man), 72)
    # how close are the separately processed segments to the same samples of the cached bags (descriptive)
    ok = ~ds['bad']
    r_pre = float(np.mean([np.corrcoef(pre[i][ok[i]][:, 768:].ravel(), xb[i][ok[i]][:, 768:1024].astype(np.float32).ravel())[0, 1] for i in range(0, len(man), 7)]))
    r_post = float(np.mean([np.corrcoef(post[i][ok[i]].ravel(), xb[i][ok[i]][:, 1024:].astype(np.float32).ravel())[0, 1] for i in range(0, len(man), 7)]))

    logit = {k: fit_predict(F[k], ds, folds) for k in SETS}
    saved = pd.read_csv(V5 / 'runs' / 'mmn' / 'controls' / 'erp' / 'predictions.csv')
    assert np.array_equal(saved.item.to_numpy(), ds['item'])
    repro = float(np.abs(saved.logit.to_numpy() - logit['POST-bag']).max())
    per, by_task, res = {}, {}, {}
    for j, k in enumerate(SETS):
        per[k], by_task[k] = usual(logit[k], ds)
        v = per[k].to_numpy()
        res[k] = dict(usual=float(v.mean()), interval=interval(v, j), above_half=int((v > 0.5).sum()), people=int(len(v)),
                      by_recording_type={t: float(a) for t, a in by_task[k].items()})
    for j, (a, b) in zip((4, 5), (('PRE-bag', 'PRE-separate'), ('POST-bag', 'POST-separate'))):
        d = (per[a] - per[b]).to_numpy()
        res[f'{a} minus {b}'] = dict(difference=float(d.mean()), interval=interval(d, j), positive=int((d > 0).sum()), people=int(len(d)))
    meta = dict(declared='RECONSTRUCTION_PROTOCOL.md, Addendum 5, item 3 (22 Nov 2026)', raw_root=str(root), bags=int(len(man)),
                people=int(man.person.nunique()), post_windows_samples=POST_WINS, pre_windows_samples=PRE_WINS,
                post_bag_max_abs_logit_difference_from_saved_baseline=repro,
                mean_correlation_separate_vs_bag_same_samples=dict(pre_last_instance=r_pre, post_instance=r_post),
                seconds=round(time.time() - t0, 1))
    (OUT / 'mmn_prestim_control.json').write_text(json.dumps(dict(meta=meta, results=res), indent=1))
    pd.DataFrame(dict(item=ds['item'], unit=ds['unit'], task=ds['task'], label=ds['y'].astype(int), **{k: logit[k] for k in SETS})).to_csv(OUT / 'mmn_prestim_predictions.csv', index=False)
    np.savez_compressed(OUT / 'mmn_prestim_features.npz', item=ds['item'], **{k.replace('-', '_'): F[k] for k in SETS})
    lines = ['POST HOC (Addendum 5, item 3): pre-stimulus control for the event-related baseline, auditory dataset',
             f'{len(man)} bags, {man.person.nunique()} participants; raw files read from {root}',
             f'POST-bag against the saved predeclared baseline (runs/mmn/controls/erp): max |logit difference| = {repro:.2e}',
             f'separately processed segments against the same samples of the cached bags: mean r = {r_pre:.3f} (last 2 s before the target), {r_post:.3f} (2 s from the target)',
             '', 'usual AUROC (within participant x recording), percentile interval over participants (10,000 resamples), participants above 0.5, and by recording type']
    for k in SETS:
        r = res[k]
        lines.append(f"  {k:14s} {r['usual']:.3f} [{r['interval'][0]:.3f}, {r['interval'][1]:.3f}]  {r['above_half']}/{r['people']}   "
                     + '  '.join(f"{t} {a:.3f}" for t, a in r['by_recording_type'].items()))
    lines.append('')
    for k in ('PRE-bag minus PRE-separate', 'POST-bag minus POST-separate'):
        r = res[k]
        lines.append(f"  {k:30s} {r['difference']:+.3f} [{r['interval'][0]:+.3f}, {r['interval'][1]:+.3f}]  positive in {r['positive']}/{r['people']}")
    (OUT / 'mmn_prestim_control.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
