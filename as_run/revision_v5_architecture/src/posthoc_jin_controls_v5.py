"""POST HOC (RECONSTRUCTION_PROTOCOL.md, Addendum 5, items 4 and 5; declared 22 Nov 2026).

Item 4  The Jin timing ("clock"), behaviour and v2 band-power controls with TRAINING-ONLY standardisation: the raw
        feature columns are standardised with the mean and SD of the fold's training probes, in place of the frozen
        z-score within each recording x task over all its probes.  Same 2,416 probes, folds, classifier and scores.
Item 5  The usual AUROC of the timing and behaviour controls (both standardisations) and of the five networks on only
        the 926 probes that enter both W and X, next to their W, X and T.  Descriptive: the usual and the
        mirror-balanced scores are different estimands.
The frozen controls stay the main ones.  The v2 band-power control was not predeclared (Addendum 4).  Nothing frozen
is changed.  The feature code is the v2 code that src/controls_v5.py imports (analyze.py, raise_signal.py on the DATA
partition; hashes in logs/controls_provenance.txt).

Run:  PYTHONDONTWRITEBYTECODE=1 python -B src/posthoc_jin_controls_v5.py
Output: results/posthoc_20261122/jin_controls_posthoc.{txt,json}, jin_controls_posthoc_predictions.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SRC = Path(__file__).resolve().parent
V5 = SRC.parent
V2 = Path('/media/shailendra-yadav/DATA/IIT Roorkee/IIT Roorkee/Jin_gap_check')
OUT = V5 / 'results' / 'posthoc_20261122'
for p in (V5.parent / 'Jin_gap_check', V2, V5.parent / 'revision_v3' / 'src', SRC):
    sys.path.insert(0, str(p))
import analyze as A                       # noqa: E402  (v2 feature code, read only)
import raise_signal as R                  # noqa: E402
import scoring as S                       # noqa: E402  (v3 mirror-balanced scores, as evaluate_v5.py uses them)
import data_jin as DJ                     # noqa: E402

N_BOOT = 10000
CONTROLS = ['clock', 'behaviour', 'v2_band_power']
NETS = ['A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet']


def fit_predict(F, ds, folds, scale):
    """controls_v5.fit_predict, copied."""
    logit = np.full(len(ds['y']), np.nan)
    for f in folds:
        tr, te = np.isin(ds['unit'], f['train']), np.isin(ds['unit'], f['assessment'])
        X = F.astype(float).copy()
        if scale:
            mu, sd = np.nanmean(X[tr], axis=0), np.nanstd(X[tr], axis=0)
            X = (X - mu) / np.where(sd > 0, sd, 1.0)
        X[~np.isfinite(X)] = 0.0
        clf = LogisticRegression(C=45.0 / X.shape[1], class_weight='balanced', max_iter=5000).fit(X[tr], ds['y'][tr])
        logit[te] = clf.decision_function(X[te])
    assert np.isfinite(logit).all()
    return logit


def usual_units(logit, ds, m=None):
    """Per-unit usual AUROC (Part J8): inside unit x task cells with >= 4 probes of each class, mean over a unit's cells."""
    m = np.ones(len(logit), bool) if m is None else m
    cells, probes = {}, 0
    for c in np.unique(ds['cell'][m]):
        k = m & (ds['cell'] == c)
        y = ds['y'][k]
        if (y == 1).sum() >= 4 and (y == 0).sum() >= 4:
            cells[c] = roc_auc_score(y, logit[k])
            probes += int(k.sum())
    cell = pd.Series(cells, dtype=float)
    return cell.groupby(cell.index.str.split('/').str[0]).mean().sort_index(), len(cell), probes


def interval(v, j):
    rng = np.random.default_rng([20261122, 5, j])
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    return [float(q) for q in np.percentile(v[idx].mean(axis=1), [2.5, 97.5])]


def losses(logit, y):
    z = np.clip(logit, -30, 30)
    return float(np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z)).mean()), float(((1 / (1 + np.exp(-z)) - y) ** 2).mean())


def wxt(logit, ds):
    w, x = S.balanced(logit, ds, 'W'), S.balanced(logit, ds, 'X')
    return dict(W=float(w), X=float(x), T=float(S.A_W * w + (1 - S.A_W) * x))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((V5 / 'RUN_MATRIX_JIN.json').read_text())
    folds = cfg['splits']['jin']
    ds = DJ.load(with_eeg=False)
    y = ds['y']
    meta, f, _ = R.load()
    bt = R.behaviour_and_time(meta)
    group = meta.group.to_numpy()
    valid = meta.ok.to_numpy(bool) & (meta['hist'].to_numpy() >= A.MIN_HIST_MAIN)
    rows = ds['manifest_row']
    assert np.array_equal(meta.label.to_numpy()[rows], y)
    raw = {'clock': np.column_stack([meta['t0'].to_numpy(), bt.since_block_start, bt.probe_in_block, bt.block_no]).astype(float),
           'behaviour': bt[['mean_rt', 'sd_rt', 'err_rate', 'last_rt', 'last_err']].to_numpy(float),
           'v2_band_power': f['base']}                                              # float32, as controls_v5.py passes it
    summary = pd.read_csv(V5 / 'results' / 'jin_summary.csv').set_index('model')
    sub = pd.read_csv(V5 / 'results' / 'jin_balanced_probes_entering_W_and_X.csv')
    m926 = np.isin(ds['item'], sub.item.to_numpy())
    assert m926.sum() == len(sub) == 926

    res, logits = {}, {}
    for j, name in enumerate(CONTROLS):
        stored = pd.read_csv(V5 / 'runs' / 'jin' / 'controls' / name / 'predictions.csv')
        assert np.array_equal(stored.item.to_numpy(), ds['item'])
        frozen = fit_predict(A.zscore(raw[name], group, valid)[rows], ds, folds, scale=False)
        repro = float(np.abs(frozen - stored.logit.to_numpy()).max())
        assert repro < 1e-9, (name, repro)
        train_only = fit_predict(raw[name][rows], ds, folds, scale=True)
        logits[f'{name}|frozen'], logits[f'{name}|training_only'] = stored.logit.to_numpy(), train_only
        u_f, _, _ = usual_units(stored.logit.to_numpy(), ds)
        u_t, n_cells, n_probes = usual_units(train_only, ds)
        row = summary.loc[f'control:{name}']
        assert abs(float(u_f.mean()) - row.usual_seed_mean_of_units) < 1e-12
        d = (u_f - u_t).to_numpy()
        nll_f, br_f = losses(stored.logit.to_numpy(), y)
        nll_t, br_t = losses(train_only, y)
        res[name] = dict(frozen=dict(usual=float(u_f.mean()), interval=[float(row.usual_ci_lo), float(row.usual_ci_hi)], above_half=int((u_f > 0.5).sum()),
                                     units=int(len(u_f)), nll=nll_f, brier=br_f, **wxt(stored.logit.to_numpy(), ds)),
                         training_only=dict(usual=float(u_t.mean()), interval=interval(u_t.to_numpy(), 10 + j), above_half=int((u_t > 0.5).sum()),
                                            units=int(len(u_t)), cells=int(n_cells), probes=int(n_probes), nll=nll_t, brier=br_t, **wxt(train_only, ds)),
                         frozen_minus_training_only=float(d.mean()), units_frozen_higher=int((d > 0).sum()),
                         refit_of_frozen_max_abs_logit_difference=repro)

    # item 5: the usual AUROC on only the probes that enter W and X
    item5 = {}
    for key in ('clock|frozen', 'clock|training_only', 'behaviour|frozen', 'behaviour|training_only'):
        u_all, _, _ = usual_units(logits[key], ds)
        u_sub, n_cells, n_probes = usual_units(logits[key], ds, m926)
        item5[key] = dict(usual_all=float(u_all.mean()), units_all=int(len(u_all)), usual_926=float(u_sub.mean()), units_926=int(len(u_sub)),
                          cells_926=int(n_cells), probes_926=int(n_probes), **wxt(logits[key], ds))
    per = pd.read_csv(V5 / 'results' / 'jin_per_item_predictions.csv', float_precision='round_trip')
    where = pd.Series(np.arange(len(ds['item'])), index=ds['item'])
    for net in NETS:
        ua, us, ws = [], [], []
        for seed, g in per[per.model == net].groupby('seed'):
            v = np.full(len(y), np.nan)
            v[where.reindex(g.item).to_numpy()] = g.logit.to_numpy()
            assert np.isfinite(v).all()
            ua.append(usual_units(v, ds)[0])
            s_, n_cells, n_probes = usual_units(v, ds, m926)
            us.append(s_)
            ws.append(wxt(v, ds))
        u_all, u_sub = pd.concat(ua, axis=1).mean(axis=1), pd.concat(us, axis=1).mean(axis=1)
        assert abs(float(u_all.mean()) - summary.loc[net].usual_seed_mean_of_units) < 1e-12
        item5[net] = dict(usual_all=float(u_all.mean()), units_all=int(len(u_all)), usual_926=float(u_sub.mean()), units_926=int(len(u_sub)),
                          cells_926=int(n_cells), probes_926=int(n_probes), **{k: float(np.mean([w[k] for w in ws])) for k in 'WXT'})
    meta_ = dict(declared='RECONSTRUCTION_PROTOCOL.md, Addendum 5, items 4 and 5 (22 Nov 2026)', probes=int(len(y)), probes_entering_W_and_X=int(m926.sum()),
                 mind_wandering_among_them=int(y[m926].sum()), units_among_them=int(len(set(ds['unit'][m926]))), v2_code=str(V2))
    (OUT / 'jin_controls_posthoc.json').write_text(json.dumps(dict(meta=meta_, item4=res, item5=item5), indent=1))
    pd.DataFrame(dict(item=ds['item'], unit=ds['unit'], task=ds['task'], label=y.astype(int), enters_W_and_X=m926, **logits)).to_csv(OUT / 'jin_controls_posthoc_predictions.csv', index=False)
    L = ['POST HOC (Addendum 5, items 4 and 5): Jin controls', f'{len(y)} probes; frozen predictions refitted from the features: max |logit difference| '
         + ', '.join(f"{k} {res[k]['refit_of_frozen_max_abs_logit_difference']:.1e}" for k in CONTROLS), '',
         'ITEM 4  usual AUROC [percentile interval over units], units above 0.5, NLL, Brier, W, X, T',
         '        frozen = z-score within recording x task over all its probes (the stored predictions; interval of the record)',
         '        training-only = raw columns standardised with the training probes of the fold']
    for k in CONTROLS:
        for v in ('frozen', 'training_only'):
            r = res[k][v]
            L.append(f"  {k:14s} {v:14s} {r['usual']:.3f} [{r['interval'][0]:.3f}, {r['interval'][1]:.3f}]  {r['above_half']}/{r['units']}  "
                     f"NLL {r['nll']:.3f}  Brier {r['brier']:.3f}  W {r['W']:.3f}  X {r['X']:.3f}  T {r['T']:.3f}")
        L.append(f"  {k:14s} frozen minus training-only {res[k]['frozen_minus_training_only']:+.3f} (frozen higher in {res[k]['units_frozen_higher']} units)")
    L += ['', f"ITEM 5  usual AUROC on only the {int(m926.sum())} probes that enter both W and X (same cell rule), next to all probes and W, X, T",
          '        descriptive: the usual and the mirror-balanced scores are different estimands']
    for k, r in item5.items():
        L.append(f"  {k:24s} all probes {r['usual_all']:.3f} ({r['units_all']} units)   926 probes {r['usual_926']:.3f} ({r['units_926']} units, {r['cells_926']} cells, "
                 f"{r['probes_926']} probes)   W {r['W']:.3f}  X {r['X']:.3f}  T {r['T']:.3f}")
    (OUT / 'jin_controls_posthoc.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
