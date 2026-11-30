"""Scores used for every model of revision v3 (neural and classical), computed from per-probe logits.

usual      AUROC inside identity unit x task (>= 4 probes of each class), mean over tasks, then over units
W, X       mirror-balanced scores (Jin_gap_check/clock_proof.py: pair_counts, balance), balanced inside unit x task
T          0.556 * W + 0.444 * X  (fixed weights, EVALUATION_ASSUMPTIONS.md)
NLL, Brier, calibration (10-bin reliability gap, calibration slope and intercept)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Jin_gap_check'))
import clock_proof as CP                 # noqa: E402

A_W = 445.0 / 800.0
MIN_PER_CLASS = 4


def usual_by_unit(s, ds):
    """AUROC per identity unit (mean over its scorable tasks) and per cell."""
    cells = {}
    for c in np.unique(ds['cell']):
        m = ds['cell'] == c
        y = ds['y'][m]
        if (y == 1).sum() >= MIN_PER_CLASS and (y == 0).sum() >= MIN_PER_CLASS:
            cells[c] = roc_auc_score(y, s[m])
    cell = pd.Series(cells, dtype=float)
    unit = cell.groupby(cell.index.str.split('/').str[0]).mean()
    return unit, cell


def balanced_parts(s, ds, which):
    """Numerator and denominator of the mirror-balanced score per identity unit (so units can be resampled)."""
    group, slot = (ds['block'], ds['pos']) if which == 'W' else (ds['samepos'], ds['slot_block'])
    num, den = {}, {}
    for c in np.unique(ds['cell']):
        m = ds['cell'] == c
        n_, d_, _ = CP.balance(*CP.pair_counts(s[m], ds['y'][m], group[m], slot[m]))
        u = c.split('/')[0]
        num[u], den[u] = num.get(u, 0.0) + n_, den.get(u, 0.0) + d_
    return pd.Series(num), pd.Series(den)


def balanced(s, ds, which):
    num, den = balanced_parts(s, ds, which)
    return float(num.sum() / den.sum())


def probability_scores(logit, y):
    p = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    eps = 1e-7
    nll = float(-np.mean(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))))
    brier = float(np.mean((p - y) ** 2))
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins)))
    if np.std(logit) > 1e-9:
        cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit[:, None], y)
        slope, intercept = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    else:
        slope, intercept = np.nan, np.nan
    return dict(nll=nll, brier=brier, reliability_gap=ece, calibration_slope=slope, calibration_intercept=intercept)


def all_scores(logit, ds):
    unit, cell = usual_by_unit(logit, ds)
    w, x = balanced(logit, ds, 'W'), balanced(logit, ds, 'X')
    out = dict(usual=float(unit.mean()), W=w, X=x, T=A_W * w + (1 - A_W) * x, units_in_usual=int(len(unit)), cells_in_usual=int(len(cell)))
    out.update(probability_scores(logit, ds['y']))
    prior = np.full(len(logit), np.log(ds['y'].mean() / (1 - ds['y'].mean())))
    out['nll_of_constant_prior'] = probability_scores(prior, ds['y'])['nll']
    for t in np.unique(ds['task']):
        out[f'usual_{t}'] = float(np.mean([v for c, v in cell.items() if c.endswith('/' + t)]))
    for sess in np.unique(ds['session']):
        vals = []
        for c in np.unique(ds['cell']):
            m = (ds['cell'] == c) & (ds['session'] == sess)
            y = ds['y'][m]
            if (y == 1).sum() >= 2 and (y == 0).sum() >= 2:
                vals.append(roc_auc_score(y, logit[m]))
        out[f'usual_session{sess}'] = float(np.mean(vals))
    return out, unit


def bootstrap_units(values, rng, n=10000):
    """Percentile interval of the mean over identity units (predictions held fixed)."""
    v = np.asarray(values, float)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def bootstrap_balanced_difference(parts_a, parts_b, rng, n=5000):
    """Interval for a difference of balanced scores, resampling identity units (predictions held fixed)."""
    units = parts_a[0].index
    na, da, nb, db = (p.reindex(units).to_numpy() for p in (*parts_a, *parts_b))
    idx = rng.integers(0, len(units), (n, len(units)))
    d = na[idx].sum(axis=1) / da[idx].sum(axis=1) - nb[idx].sum(axis=1) / db[idx].sum(axis=1)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def audit_view(ds):
    """The v3 dataset in the layout that evaluation_audit.steps / pair_kinds expect."""
    n = len(ds['y'])
    return dict(use=np.ones(n, bool), cell=ds['cell'], person=ds['identity'], block=ds['block'], pos=ds['pos'],
                samepos=ds['samepos'], slot_block=ds['slot_block'], rec=ds['recording'])


def steps_and_kinds(logit, ds):
    """Usual -> balanced in steps (eligibility, weighting, mirroring) and the share of pairs ranked correctly by
    kind of pair: the computations of the evaluation audit (Part 1), applied to any per-probe score."""
    import evaluation_audit as EA
    D, y, out = audit_view(ds), ds['y'], {}
    for r in ('W', 'X'):
        st = EA.steps(logit, y, D, r)
        assert abs(st['balanced'] - balanced(logit, ds, r)) < 1e-9, 'two implementations of the balanced score disagree'
        out.update({f'{r}_{k}': v for k, v in st.items()})
    share, cnt = EA.pair_kinds(logit, y, D)
    out.update(same_block=float(share[0]), other_block_same_session=float(share[1]), other_session=float(share[2]),
               n_same_block=int(cnt[0]), n_other_block_same_session=int(cnt[1]), n_other_session=int(cnt[2]))
    return out
