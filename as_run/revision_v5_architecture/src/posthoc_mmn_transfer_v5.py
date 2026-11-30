"""POST HOC (RECONSTRUCTION_PROTOCOL.md, Addendum 6, item 3; declared 23 Nov 2026 before this file existed).

Does the event-related baseline of the auditory dataset transfer to a condition it was not fitted on?  Every
participant hears the same sequence, so each class is tied to particular sounds; a baseline fitted on other
participants may learn the response to those sounds.  Here the same 72 features, classifier and participant-disjoint
folds are used, but
  (a) the baseline is fitted on the training participants' bags of two conditions and predicts the assessment
      participants' bags of the third (leave one condition out);
  (b) it is fitted on one condition and tested on another (3 x 3 table; the diagonal is the same condition).
`as` and `ac` use different sounds but the same sequence of train lengths; `ascr` shares neither with them.
Nothing here changes a frozen file or score, and nothing here concerns the networks.

Run:  PYTHONDONTWRITEBYTECODE=1 python -B src/posthoc_mmn_transfer_v5.py
Output: results/posthoc_20261122/mmn_transfer.{txt,json}, mmn_transfer_predictions.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SRC = Path(__file__).resolve().parent
V5 = SRC.parent
sys.path.insert(0, str(SRC))
import data_mmn as DM                     # noqa: E402

OUT = V5 / 'results' / 'posthoc_20261122'
CONDS = ['as', 'ac', 'ascr']
N_BOOT = 10000


def fit_predict(F, y, tr, te):
    """The baseline's classifier (controls_v5.fit_predict, scale=True) for one training and one test set of rows."""
    X = F.astype(float).copy()
    mu, sd = np.nanmean(X[tr], axis=0), np.nanstd(X[tr], axis=0)
    X = (X - mu) / np.where(sd > 0, sd, 1.0)
    X[~np.isfinite(X)] = 0.0
    clf = LogisticRegression(C=45.0 / X.shape[1], class_weight='balanced', max_iter=5000).fit(X[tr], y[tr])
    return clf.decision_function(X[te])


def auc(s, y):
    p, n = s[y == 1], s[y == 0]
    return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def cells(logit, ds):
    """AUROC inside every participant x recording cell (all 65 have at least 4 bags of each class)."""
    d = pd.DataFrame(dict(u=ds['unit'], task=ds['task'], y=ds['y'].astype(int), s=logit))
    rows = []
    for (u, k), g in d.groupby(['u', 'task']):
        assert (g.y == 1).sum() >= 4 and (g.y == 0).sum() >= 4
        rows.append(dict(u=u, task=k, a=auc(g.s.to_numpy(), g.y.to_numpy())))
    return pd.DataFrame(rows).pivot(index='u', columns='task', values='a')[CONDS]


def interval(v, j):
    rng = np.random.default_rng([20261123, 6, j])
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    return [float(q) for q in np.percentile(v[idx].mean(axis=1), [2.5, 97.5])]


def main():
    cfg = json.loads((V5 / 'RUN_MATRIX_MMN.json').read_text())
    folds = cfg['splits']['mmn']
    ds = DM.load(with_eeg=False)
    y, unit, task = ds['y'], ds['unit'], ds['task']
    z = np.load(OUT / 'mmn_prestim_features.npz')                              # the baseline's features, written by posthoc_mmn_prestim_v5.py
    assert np.array_equal(z['item'], ds['item'])
    F = z['POST_bag']
    frozen = pd.read_csv(V5 / 'runs' / 'mmn' / 'controls' / 'erp' / 'predictions.csv')
    assert np.array_equal(frozen.item.to_numpy(), ds['item'])
    # the features must be those of the frozen baseline: refit it and compare
    refit = np.full(len(y), np.nan)
    for f in folds:
        tr, te = np.isin(unit, f['train']), np.isin(unit, f['assessment'])
        refit[te] = fit_predict(F, y, tr, te)
    repro = float(np.abs(refit - frozen.logit.to_numpy()).max())
    assert repro < 1e-9, repro
    ref = cells(frozen.logit.to_numpy(), ds)

    # (a) leave one condition out
    loco = np.full(len(y), np.nan)
    for f in folds:
        for h in CONDS:
            tr = np.isin(unit, f['train']) & (task != h)
            te = np.isin(unit, f['assessment']) & (task == h)
            loco[te] = fit_predict(F, y, tr, te)
    assert np.isfinite(loco).all()
    a = cells(loco, ds)
    res = dict(all=dict(score=float(a.mean(axis=1).mean()), interval=interval(a.mean(axis=1).to_numpy(), 0), people=int(len(a)),
                        above_half=int((a.mean(axis=1) > 0.5).sum()), frozen=float(ref.mean(axis=1).mean())))
    for j, h in enumerate(CONDS, start=1):
        v, r = a[h].dropna(), ref[h].dropna()
        res[h] = dict(score=float(v.mean()), interval=interval(v.to_numpy(), j), people=int(len(v)), above_half=int((v > 0.5).sum()),
                      frozen=float(r.mean()), frozen_minus_held_out=float((r - v).mean()))
    # (b) fit on one condition, test on another
    table = {}
    for fit_c in CONDS:
        logit = {b: np.full(len(y), np.nan) for b in CONDS}
        for f in folds:
            tr = np.isin(unit, f['train']) & (task == fit_c)
            for b in CONDS:
                te = np.isin(unit, f['assessment']) & (task == b)
                logit[b][te] = fit_predict(F, y, tr, te)
        table[fit_c] = {}
        for b in CONDS:
            m = task == b
            d = pd.DataFrame(dict(u=unit[m], y=y[m].astype(int), s=logit[b][m]))
            table[fit_c][b] = float(np.mean([auc(g.s.to_numpy(), g.y.to_numpy()) for _, g in d.groupby('u')]))
    meta = dict(declared='RECONSTRUCTION_PROTOCOL.md, Addendum 6, item 3 (23 Nov 2026)', bags=int(len(y)), people=int(len(set(unit))),
                refit_of_frozen_baseline_max_abs_logit_difference=repro,
                training_bags_per_fold_leave_one_out={h: [int((np.isin(unit, f['train']) & (task != h)).sum()) for f in folds] for h in CONDS})
    (OUT / 'mmn_transfer.json').write_text(json.dumps(dict(meta=meta, leave_one_condition_out=res, fit_on_row_test_on_column=table), indent=1))
    pd.DataFrame(dict(item=ds['item'], unit=unit, task=task, label=y.astype(int), frozen_baseline=frozen.logit.to_numpy(), leave_one_condition_out=loco)).to_csv(OUT / 'mmn_transfer_predictions.csv', index=False)
    L = ['POST HOC (Addendum 6, item 3): the event-related baseline fitted without the tested condition, auditory dataset',
         f'{len(y)} bags, {len(set(unit))} participants; refit of the frozen baseline from these features: max |logit difference| = {repro:.2e}', '',
         '(a) leave one condition out: AUROC inside each participant\'s recording of the held-out condition, mean over participants',
         '    [percentile interval over participants, 10,000 resamples], participants above 0.5, and the frozen baseline (fitted on all three conditions)']
    for k in ['all'] + CONDS:
        r = res[k]
        L.append(f"    {k:5s} {r['score']:.3f} [{r['interval'][0]:.3f}, {r['interval'][1]:.3f}]  {r['above_half']}/{r['people']}   frozen {r['frozen']:.3f}"
                 + (f"   frozen minus held-out {r['frozen_minus_held_out']:+.3f}" if k != 'all' else '   (mean of a participant\'s recordings)'))
    L += ['', '(b) fitted on the row condition, tested on the column condition (participants disjoint; mean AUROC over participants)',
          '          ' + '  '.join(f'{c:>6s}' for c in CONDS)]
    for fit_c in CONDS:
        L.append(f'    {fit_c:5s} ' + '  '.join(f'{table[fit_c][b]:6.3f}' for b in CONDS))
    (OUT / 'mmn_transfer.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
