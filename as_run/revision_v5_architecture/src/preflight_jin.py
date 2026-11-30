"""Verification of the real Jin learning pipeline before any scientific fit (revision v5, brief section 6).

Only TRAINING identities of fold 0 are used for anything that trains; no validation or assessment label is read by
the training parts.  Diagnostic weights are discarded (nothing is saved except logs and figures).

  P1  labels: manifest answers -> binary labels ({1,2} -> 0, {3,5} -> 1, {4,6} never present), counts
  P2  identities and folds: units, 26/27 grouping, sessions of a unit together, every unit assessed exactly once
  P3  array addressing: loader output equals the cache re-read independently; channel order; physical units
  P4  independent re-derivation of bags from the raw BDF (mne read, direct convolution, least-squares detrend)
  P5  shapes, masks and flagged electrodes on real batches; model outputs ignore padded/flagged content
  P6  phase on versus off on real bags (A order-sensitive, D not)
  P7  finite losses, activations and gradients; parameters change after one step (every condition)
  P8  checkpoint save / reload reproduces predictions exactly
  P9  overfit diagnostic: 64 training bags (32 per class) from fold-0 training identities, every condition
  P10 time and memory of one full training epoch of fold 0 (training identities only) per condition

Run:  python src/preflight_jin.py [--skip-raw]   ->  logs/preflight_jin.txt, audit/preflight_jin_waveforms.png
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_jin as D                      # noqa: E402
import patchmil_v5 as P                   # noqa: E402
import train_v5 as T                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]
ROOT = Path('/media/shailendra-yadav/DATA1/IIT Roorkee/IIT Roorkee')
CONDS = ('A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet')
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def check(ok, what):
    say(f'   [{"PASS" if ok else "FAIL"}] {what}')
    if not ok:
        check.failures.append(what)


check.failures = []


def cfg_for_preflight():
    return dict(amp=False, eval_batch=32, schedule=dict(max_epochs=1, patience=1, selection_metric='validation_usual_auroc'),
                optim=dict(patchmil=dict(optimizer='adamw', lr=5e-4, weight_decay=1e-4, microbatch=16, accumulate=1),
                           eegnet=dict(optimizer='adam', lr=1e-3, weight_decay=0.0, microbatch=16, accumulate=1)))


def p1_p2(ds, man):
    say('\n== P1 labels ==')
    t = ds['table']
    ans = pd.to_numeric(t.raw_content_answer, errors='coerce')
    check(set(np.unique(ds['y'])) == {0.0, 1.0}, f'labels are 0/1 ({int((ds["y"] == 0).sum())} on task, {int((ds["y"] == 1).sum())} mind wandering, {len(ds["y"])} probes)')
    check(bool(np.all(ds['y'][ans.isin([1, 2]).to_numpy()] == 0)) and bool(np.all(ds['y'][ans.isin([3, 5]).to_numpy()] == 1)), 'answers {1,2} -> on task, {3,5} -> mind wandering')
    check(not ans.isin([4, 6]).any() and ans.isin([1, 2, 3, 5]).all(), 'no answer 4 or 6 (or other) among the analysed probes')
    allans = pd.to_numeric(man.raw_content_answer, errors='coerce')
    say(f'   manifest: {len(man)} probe rows; answers among them: {allans.value_counts(dropna=False).sort_index().to_dict()}')
    beh_dir = V5.parent / 'Dataset' / 'Jin_Label_details' / 'beh'
    bad_rec = []
    for rec, g in man.groupby('recording'):
        beh = pd.read_csv(beh_dir / f'subject-{g.participant_code.iloc[0]}_s{g.session.iloc[0]}.csv', dtype=str, keep_default_na=False, encoding_errors='replace')
        pr = np.flatnonzero(beh.probe_on.to_numpy() == '1')
        ans = pd.to_numeric(beh.response_probe_content.iloc[pr], errors='coerce').to_numpy()
        g = g.sort_values('probe_in_recording')
        if not (len(pr) == len(g) and np.array_equal(g.behaviour_log_row.to_numpy(), pr)
                and np.array_equal(ans, g.raw_content_answer.to_numpy(float), equal_nan=True)):
            bad_rec.append(rec)
    check(not bad_rec, f'every manifest row points at a probe row (probe_on == 1) of its behaviour log and carries that row\'s content '
                       f'answer ({man.recording.nunique()} recordings, {len(man)} probes; mismatches: {bad_rec})')
    say('\n== P2 identities and folds ==')
    units = sorted(set(ds['unit']))
    say(f'   {len(units)} identity units; probes per unit {pd.Series(ds["unit"]).value_counts().min()}-{pd.Series(ds["unit"]).value_counts().max()}')
    rec_units = t.groupby('participant_code').identity_unit.nunique()
    check(int(rec_units.max()) == 1, 'every participant code maps to one identity unit (sessions of a person stay together)')
    g = t.groupby('identity_unit').participant_code.unique()
    multi = {u: sorted(map(str, v)) for u, v in g.items() if len(v) > 1}
    say(f'   identity units joining several participant codes: {multi}')
    check(any(set(v) >= {'26', '27'} for v in multi.values()), 'participant codes 26 and 27 are grouped in one identity unit')
    folds = D.folds(ds['unit'])
    assessed = sorted(u for f in folds for u in f['assessment'])
    check(assessed == units, 'every identity unit is assessed in exactly one fold')
    for f in folds:
        idx = D.split_index(ds, f)
        check(len(set(ds['unit'][idx['train']]) & set(ds['unit'][idx['assessment']])) == 0 and len(set(ds['unit'][idx['validation']]) & set(ds['unit'][idx['assessment']])) == 0,
              f'{f["split"]}: train {len(idx["train"])}, validation {len(idx["validation"])}, assessment {len(idx["assessment"])} probes; identity-disjoint')
    return folds


def zscore_valid(x, ok_inst, inst=256):
    """Independent re-implementation of the v5 bag normalisation: per channel over the unmasked instances, masked
    instances set to zero (float64)."""
    ok = np.repeat(ok_inst, inst)
    out = np.zeros_like(x)
    v = x[:, ok]
    v = v - v.mean(axis=1, keepdims=True)
    sd = v.std(axis=1, keepdims=True)
    out[:, ok] = v / np.where(sd > 1e-6, sd, 1)
    return out


def p3(ds):
    say('\n== P3 addressing, channel order, units ==')
    cache = json.loads((D.BAGS / 'manifest.json').read_text())
    firstlast = {tuple(r['channels_first_last']) for r in cache['recordings'] if r['status'] == 'ok'}
    check(firstlast == {('A1', 'D32')}, f'every cached recording starts with A1 and ends with D32 ({len(cache["recordings"])} recordings; full order checked from the raw headers below)')
    import mne
    expected = [f'{b}{i}' for b in 'ABCD' for i in range(1, 33)]
    wrong = [r for r in sorted(ds['table'].recording.unique())
             if mne.io.read_raw_bdf(ROOT / 'Dataset' / 'Jin_Data' / 'eeg' / f'{r}.bdf', preload=False, verbose='ERROR').ch_names[:128] != expected]
    check(not wrong, f'the first 128 channels of every raw BDF header are A1..A32, B1..B32, C1..C32, D1..D32 in order (mismatches: {wrong})')
    rng = np.random.default_rng(0)
    masked = np.flatnonzero(ds['n_valid'] < ds['n_inst'])
    pick = np.concatenate([rng.choice(len(ds['y']), 30, replace=False), rng.choice(masked, 10, replace=False)])
    worst = 0.0
    for i in pick:
        r = ds['table'].iloc[i]
        x = np.load(D.BAGS / r.bag_file, mmap_mode='r')[r.bag_row][:, -ds['n_inst'] * D.INST:].astype(np.float64)
        x = zscore_valid(x, ds['instance_ok'][i])
        bad = np.load(D.BAGS / r.bag_file.replace('_X.npy', '_bad.npy'))[r.bag_row]
        x[bad] = 0
        worst = max(worst, float(np.abs(x - ds['X'][i].astype(np.float64)).max()))
    check(worst < 1e-2, f'40 probes (10 with masked instances): loader output equals an independent re-read of the cache (max |diff| {worst:.2e}, float16 storage)')
    scales = np.concatenate([np.load(D.BAGS / f.replace('_X.npy', '_scale_uV.npy'))[g.bag_row.to_numpy()][~np.load(D.BAGS / f.replace('_X.npy', '_bad.npy'))[g.bag_row.to_numpy()]]
                             for f, g in ds['table'].groupby('bag_file')])
    q = np.quantile(scales, [0.01, 0.5, 0.99])
    check(2 < q[1] < 40, f'per-channel SD before z-scoring (microvolts, good channels): 1% {q[0]:.1f}, median {q[1]:.1f}, 99% {q[2]:.1f}')
    ms, ss = [], []
    for i in pick:
        okc = ~ds['bad'][i]
        v = ds['X'][i].astype(np.float32)[okc][:, np.repeat(ds['instance_ok'][i], D.INST)]
        ms.append(np.abs(v.mean(axis=1)).max())
        ss.append(np.abs(v.std(axis=1) - 1).max())
    check(max(ms) < 1e-2 and max(ss) < 1e-2, 'every good channel of a bag has mean 0 and SD 1 over its unmasked instances')
    check(bool(np.all(ds['X'][pick][ds['bad'][pick]] == 0)), f'flagged channels are zero (flagged per probe: median {np.median(ds["n_bad"]):.0f}, max {ds["n_bad"].max()})')


def p4(ds, n=3):
    say('\n== P4 independent re-derivation from the raw BDF ==')
    import mne
    from scipy import signal
    fir = signal.firwin(257, 45.0, fs=512.0, window='hamming')
    t = ds['table']
    rng = np.random.default_rng(1)
    recs = rng.choice(sorted(t.recording.unique()), n, replace=False)
    masked_recs = sorted(t.recording[ds['n_valid'] < ds['n_inst']].unique())
    recs = list(recs) + [rng.choice(masked_recs)]
    for j, rec in enumerate(recs):
        rows = np.flatnonzero(t.recording.to_numpy() == rec)
        if j == len(recs) - 1:
            rows = rows[ds['n_valid'][rows] < ds['n_inst']]                    # one bag with masked instances
        i = int(rng.choice(rows))
        r = t.iloc[i]
        raw = mne.io.read_raw_bdf(ROOT / 'Dataset' / 'Jin_Data' / 'eeg' / f'{rec}.bdf', preload=False, verbose='ERROR')
        sf = float(raw.info['sfreq'])
        stop = int(round((float(r.t0_eeg_seconds) - 0.5) * sf))
        start = stop - int(round(31.0 * sf))
        x = raw.get_data(picks=np.arange(128), start=start, stop=stop) * 1e6
        bad = ds['bad'][i]
        x = x - x[~bad].mean(axis=0, keepdims=True)
        x = x - x.mean(axis=1, keepdims=True)
        y = np.stack([np.convolve(ch, fir, mode='same') for ch in x])                      # direct convolution (v3: FFT)
        y = y[:, 256:256 + 30 * 512:4]
        inst = y.reshape(128, 15, 256)
        tt = np.arange(256, dtype=np.float64)
        A = np.column_stack([tt, np.ones_like(tt)])
        coef = np.linalg.lstsq(A, inst.reshape(-1, 256).T, rcond=None)[0]                 # least-squares line per instance
        inst = inst - (A @ coef).T.reshape(128, 15, 256)
        z = inst.reshape(128, -1)
        z = z / np.where(z.std(axis=1) > 1e-9, z.std(axis=1), 1)[:, None]
        z = zscore_valid(z[:, -ds['n_inst'] * 256:], ds['instance_ok'][i])
        z[bad] = 0
        diff = float(np.abs(z - ds['X'][i].astype(np.float64)).max())
        corr = float(np.corrcoef(z[~bad].ravel(), ds['X'][i][~bad].astype(np.float64).ravel())[0, 1])
        check(diff < 2e-2 and corr > 0.9999, f'{rec}, probe {int(r.probe_in_recording)} (t0 {float(r.t0_eeg_seconds):.2f} s on the EEG clock; '
                                             f'{int(ds["n_valid"][i])} of 5 instances unmasked): raw BDF -> bag max |diff| {diff:.2e}, r = {corr:.6f}')


def real_batch(ds, rows, dev):
    return T.batch(ds, np.asarray(rows), dev)


def p5_p6_p7_p8(ds, folds, dev, cfg):
    say('\n== P5 shapes and masks on real batches ==')
    idx = D.split_index(ds, folds[0])
    tr = idx['train']
    flagged = tr[ds['n_bad'][tr] > 0]
    masked = tr[ds['n_valid'][tr] < ds['n_inst']]
    rows = np.concatenate([flagged[:4], masked[:4], tr[:8]])
    x, inst, chan, tt = real_batch(ds, rows, dev)
    check(tuple(x.shape) == (16, ds['n_inst'], 128, 256), f'batch (bags, instances, electrodes, samples) = {tuple(x.shape)}')
    check(torch.equal(chan.cpu(), torch.from_numpy(~ds['bad'][rows])) and bool(torch.all(x[~chan[:, None, :].expand(-1, ds['n_inst'], -1)] == 0)),
          f'electrode mask equals the flags and flagged electrodes are zero ({int((~chan).sum())} flagged in this batch)')
    check(np.allclose(tt[0].cpu().numpy(), D.instance_time(ds['n_inst'])) and bool(torch.all(tt == tt[0])), f'instance times {tt[0].tolist()} s, identical for every bag')
    torch.manual_seed(0)
    a = P.build('A_full', 128, 128).to(dev).eval()
    with torch.no_grad():
        z, ev, w = a.encoder(x[:, 0], chan, return_evidence=True)
        out = a(x, inst, chan, tt)
        x2 = x.clone()
        x2[~chan[:, None, :].expand(-1, ds['n_inst'], -1)] = 1e3
        out2 = a(x2, inst, chan, tt)
    check(tuple(z.shape) == (16, 64) and tuple(ev.shape) == (16, 16, 128) and tuple(w.shape) == (16, 16), f'instance embedding {tuple(z.shape)}, electrode evidence {tuple(ev.shape)}, patch weights {tuple(w.shape)}')
    check(bool(torch.all(ev[~chan[:, None, :].expand(-1, 16, -1)] == 0)), 'flagged electrodes receive zero evidence weight')
    check(float((out - out2).abs().max()) < 1e-4, f'garbage in flagged electrodes does not change the output (max |diff| {float((out - out2).abs().max()):.1e})')
    check(bool(torch.all(x[~inst] == 0)) and int((~inst).sum()) > 0, f'masked instances (BAD_ptp) are zero ({int((~inst).sum())} masked in this batch)')
    for cond in CONDS:
        torch.manual_seed(0)
        m = P.build(cond, 128, 128).to(dev).eval()
        x3 = x.clone()
        x3[~inst] = 1e3 * torch.randn_like(x3[~inst])
        with torch.no_grad():
            d = float((m(x, inst, chan, tt) - m(x3, inst, chan, tt)).abs().max())
        check(d < 1e-4, f'{cond}: garbage in masked instances of real bags does not change the output (max |diff| {d:.1e})')
    say('\n== P6 phase on versus off (real bags) ==')
    perm = torch.randperm(ds['n_inst'], generator=torch.Generator().manual_seed(3))
    for cond in ('A_full', 'D_nophase'):
        torch.manual_seed(0)
        m = P.build(cond, 128, 128).to(dev).eval()
        with torch.no_grad():
            o1, o2 = m(x, inst, chan, tt), m(x[:, perm], inst[:, perm], chan, tt)
        d = float((o1 - o2).abs().max())
        check((d > 1e-4) == (cond == 'A_full'), f'{cond}: instances shuffled with their times held fixed -> max |change| {d:.2e} ({"order-sensitive" if d > 1e-4 else "order-invariant"})')
    say('\n== P7 finite losses, activations, gradients; parameters update ==')
    y = torch.from_numpy(ds['y'][rows]).to(dev)
    for cond in CONDS:
        torch.manual_seed(0)
        m = P.build(cond, 128, 128).to(dev).train()
        before = {k: v.detach().clone() for k, v in m.named_parameters()}
        acts = []
        hooks = [mod.register_forward_hook(lambda mod, i, o: acts.append(bool(torch.isfinite(o if torch.is_tensor(o) else o[0]).all()))) for mod in m.modules() if len(list(mod.children())) == 0]
        opt = T.make_optimizer(m, cfg['optim'][T.family_of(cond)])
        loss = nn.functional.binary_cross_entropy_with_logits(m(x, inst, chan, tt), y)
        loss.backward()
        for h in hooks:
            h.remove()
        inert = {'encoder.channel_score.bias', 'encoder.patch_score.bias', 'att_w.bias'}
        grads_ok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) and (n in inert or float(p.grad.abs().sum()) > 0)
                       for n, p in m.named_parameters() if p.requires_grad)
        opt.step()
        changed = [k for k, v in m.named_parameters() if not torch.equal(v, before[k])]
        trainable = [k for k, v in m.named_parameters() if v.requires_grad]
        check(bool(torch.isfinite(loss)) and all(acts) and grads_ok and set(trainable) - inert <= set(changed),
              f'{cond}: loss {float(loss):.4f}, {len(acts)} module outputs finite, every gradient finite and non-zero (softmax-score biases excepted), '
              f'{len(changed)}/{len(trainable)} parameter tensors changed after one step')
    say('\n== P8 checkpoint reload ==')
    for cond in ('A_full', 'E_eegnet'):
        torch.manual_seed(0)
        m = P.build(cond, 128, 128).to(dev)
        opt = T.make_optimizer(m, cfg['optim'][T.family_of(cond)])
        for _ in range(3):                                                    # a few steps, so the state is not the initial one
            m.train()
            nn.functional.binary_cross_entropy_with_logits(m(x, inst, chan, tt), torch.from_numpy(ds['y'][rows]).to(dev)).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        m.eval()
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        buf.seek(0)
        fresh = P.build(cond, 128, 128).to(dev).eval()
        fresh.load_state_dict(torch.load(buf, map_location=dev))
        with torch.no_grad():
            d = float((m(x, inst, chan, tt) - fresh(x, inst, chan, tt)).abs().max())
        check(d == 0.0, f'{cond}: a trained state (3 steps), saved and reloaded into a fresh model, reproduces the predictions exactly (max |diff| {d:.1e})')
    return rows


def p9(ds, folds, dev, cfg, steps=300):
    say('\n== P9 overfit diagnostic: 64 training bags of fold 0 (32 per class), training identities only; weights discarded ==')
    idx = D.split_index(ds, folds[0])
    tr = idx['train']
    rng = np.random.default_rng(0)
    rows = np.concatenate([rng.choice(tr[ds['y'][tr] == c], 32, replace=False) for c in (0, 1)])
    say(f'   bags from {len(set(ds["unit"][rows]))} training identity units; no validation or assessment bag is read')
    out = {}
    for cond in CONDS:
        torch.manual_seed(0)
        m = P.build(cond, 128, 128).to(dev)
        opt = T.make_optimizer(m, cfg['optim'][T.family_of(cond)])
        y = torch.from_numpy(ds['y'][rows]).to(dev)
        curve, t0 = [], time.time()
        order_rng = np.random.default_rng(0)
        for step in range(steps):
            m.train()
            sel = order_rng.choice(len(rows), 16, replace=False)
            loss = nn.functional.binary_cross_entropy_with_logits(m(*real_batch(ds, rows[sel], dev)), y[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if cond == 'E_eegnet':
                m.apply_max_norm()
            if (step + 1) % 25 == 0:
                m.eval()
                with torch.no_grad():
                    logit = torch.cat([m(*real_batch(ds, rows[i:i + 32], dev)) for i in range(0, len(rows), 32)])
                full = float(nn.functional.binary_cross_entropy_with_logits(logit, y))
                acc = float(((logit > 0).float() == y).float().mean())
                curve.append((step + 1, round(full, 4), round(acc, 3)))
        out[cond] = curve
        last = curve[-1]
        check(last[1] < 0.2 and last[2] >= 0.95, f'{cond}: loss on the 64 bags (eval mode) after {steps} steps {last[1]:.3f}, accuracy {last[2]:.3f} '
              f'({time.time() - t0:.0f} s); curve every 25 steps: {[c[1] for c in curve]}')
        del m, opt
        torch.cuda.empty_cache()
    return out


def p10(ds, folds, dev, cfg):
    say('\n== P10 time and memory: one training epoch of fold 0 (training identities only) and one validation-sized inference pass ==')
    idx = D.split_index(ds, folds[0])
    tr = idx['train']
    for cond in CONDS:
        torch.manual_seed(0)
        m = P.build(cond, 128, 128).to(dev)
        opt = T.make_optimizer(m, cfg['optim'][T.family_of(cond)])
        y_all = torch.from_numpy(ds['y'])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        m.train()
        order = np.random.default_rng(0).permutation(len(tr))
        for i in range(0, len(order), 16):
            rows = tr[order[i:i + 16]]
            loss = nn.functional.binary_cross_entropy_with_logits(m(*real_batch(ds, rows, dev)), y_all[rows].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t_train = time.time() - t0
        t0 = time.time()
        T.predict(m, ds, tr[:400], dev, cfg)
        torch.cuda.synchronize()
        say(f'   {cond:12s} {len(tr)} training bags: {t_train:.1f} s per epoch; 400-bag inference {time.time() - t0:.1f} s; peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MB')


def waveforms(ds, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for a, i in zip(axes.ravel(), rows[:4]):
        x = ds['X'][i].astype(np.float32)
        for k, ch in enumerate((0, 31, 64, 96, 127)):
            a.plot(np.arange(x.shape[1]) / 128 + float(D.instance_time(ds['n_inst'])[0] - 1), x[ch] + 6 * k, lw=0.4)
        for b in range(1, ds['n_inst']):
            a.axvline(float(D.instance_time(ds['n_inst'])[0] - 1) + 2 * b, color='k', lw=0.3, ls=':')
        r = ds['table'].iloc[i]
        a.set_title(f'{r.recording} probe {int(r.probe_in_recording)} ({r.task}), label {int(ds["y"][i])}, flagged {int(ds["n_bad"][i])}', fontsize=8)
        a.set_xlabel('s relative to the first probe question')
        a.set_yticks([0, 6, 12, 18, 24], ['A1', 'A32', 'C1', 'D1', 'D32'])
    fig.tight_layout()
    fig.savefig(V5 / 'audit' / 'preflight_jin_waveforms.png', dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-raw', action='store_true')
    ap.add_argument('--n-inst', type=int, default=5)
    args = ap.parse_args()
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = False
    cfg = cfg_for_preflight()
    t0 = time.time()
    ds = D.load(n_inst=args.n_inst)
    man = pd.read_csv(D.MANIFESTS / 'probe_manifest_v3.csv')
    say(f'preflight_jin  {time.strftime("%Y-%m-%d %H:%M:%S")}  bag = last {args.n_inst} instances ({2 * args.n_inst} s ending 1 s before t0), '
        f'v5 checks applied (stall exclusion, BAD_ptp instance masks); {len(ds["y"])} probes loaded in {time.time() - t0:.0f} s; '
        f'masked instances {int((~ds["instance_ok"]).sum())} in {int((ds["n_valid"] < ds["n_inst"]).sum())} bags; torch {torch.__version__}, {torch.cuda.get_device_name(0)}')
    say(f'inputs: {json.dumps(D.fingerprint())}')
    folds = p1_p2(ds, man)
    p3(ds)
    if not args.skip_raw:
        p4(ds)
    rows = p5_p6_p7_p8(ds, folds, dev, cfg)
    waveforms(ds, rows)
    say('   waveforms of four real bags: audit/preflight_jin_waveforms.png')
    curves = p9(ds, folds, dev, cfg)
    p10(ds, folds, dev, cfg)
    say(f'\nfailures: {len(check.failures)}' + ''.join(f'\n   {f}' for f in check.failures))
    (V5 / 'logs').mkdir(exist_ok=True)
    (V5 / 'logs' / 'preflight_jin.txt').write_text('\n'.join(LINES) + '\n')
    (V5 / 'logs' / 'preflight_jin_overfit_curves.json').write_text(json.dumps(curves, indent=1))


if __name__ == '__main__':
    main()
