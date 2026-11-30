"""Independent recomputation of the reported v5 numbers (brief, section 10).  Shares no function with evaluate_v5.py:
it reads the raw per-fit prediction files itself, rebuilds the item order from the bag manifests, computes the AUROC
from mid-ranks (scipy.stats.rankdata; evaluate_v5 uses scikit-learn), aggregates with numpy/bincount, and recomputes
the paired intervals with the same generator calls as the protocol fixes (so that they reproduce exactly).
Compares every summary score, per-unit value and contrast with results/<dataset>_*.csv (tolerance 1e-9).

Run:  python src/indep_v5.py jin|mmn   ->  results/<dataset>_independent_check.txt (and a non-zero exit on any mismatch)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

V5 = Path(__file__).resolve().parents[1]
TOL = 1e-9
PAIRS = [('A_full', 'B_mean'), ('A_full', 'D_nophase'), ('A_full', 'C_attention'), ('C_attention', 'B_mean'), ('A_full', 'E_eegnet')]
SEED_BASE = {'jin': 20261117, 'mmn': 20261118}


def items(dataset):
    """Item ids, labels, units and cells in the loaders' order, rebuilt from the manifests."""
    if dataset == 'mmn':
        m = pd.read_csv(V5 / 'manifests' / 'mmn_bags_v5.csv')
        return m.bag_id.to_numpy(), m.label.to_numpy(float), m.person.to_numpy(), (m.person + '/' + m.task).to_numpy()
    man = pd.read_csv(V5.parent / 'revision_v3' / 'manifests' / 'probe_manifest_v3.csv')
    use = man[man.in_binary_analysis].reset_index(drop=True)
    chk = pd.read_csv(V5 / 'manifests' / 'jin_instances_v5.csv').set_index('manifest_row').reindex(use.row)
    use = use[chk.included.to_numpy(bool)].reset_index(drop=True)
    return use.row.to_numpy(), use.label.to_numpy(float), use.identity_unit.to_numpy(), (use.identity_unit + '/' + use.task).to_numpy()


def auc_midrank(y, s):
    r = rankdata(s)
    n1 = (y == 1).sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def per_unit(y, s, unit, cell):
    vals = {}
    for c in np.unique(cell):
        k = cell == c
        if (y[k] == 1).sum() >= 4 and (y[k] == 0).sum() >= 4:
            vals.setdefault(c.split('/')[0], []).append(auc_midrank(y[k], s[k]))
    return {u: float(np.mean(v)) for u, v in vals.items()}


def main(dataset):
    cfg = json.loads((V5 / f'RUN_MATRIX_{dataset.upper()}.json').read_text())
    item, y, unit, cell = items(dataset)
    pos = {it: k for k, it in enumerate(item)}
    lines, bad, n_compared = [], 0, 0

    def compare(what, a, b):
        nonlocal bad, n_compared
        n_compared += 1
        ok = (np.isnan(a) and np.isnan(b)) or abs(a - b) <= TOL
        if not ok:
            bad += 1
            lines.append(f'MISMATCH {what}: independent {a!r} vs reported {b!r}')
        return ok

    unit_means, logits = {}, {}
    for cond in cfg['conditions']:
        seeds = {}
        for seed in cfg['seeds']:
            vec = np.full(len(item), np.nan)
            for sp in cfg['splits'][dataset]:
                p = pd.read_csv(V5 / 'runs' / dataset / cond / f"{sp['split']}_seed{seed}" / 'predictions.csv', float_precision='round_trip')
                p = p[p.split == 'assessment']
                vec[[pos[i] for i in p.item]] = p.logit.to_numpy()
            assert np.isfinite(vec).all()
            seeds[seed] = vec
        logits[cond] = seeds
        pu = pd.DataFrame([per_unit(y, v, unit, cell) for v in seeds.values()])
        unit_means[cond] = pu.mean(axis=0)
    rep = pd.read_csv(V5 / 'results' / f'{dataset}_summary.csv').set_index('model')
    repu = pd.read_csv(V5 / 'results' / f'{dataset}_per_unit.csv')
    for cond in cfg['conditions']:
        compare(f'{cond} usual (mean over units of seed-mean per-unit AUROC)', float(unit_means[cond].mean()), float(rep.loc[cond, 'usual_seed_mean_of_units']))
        r = repu[repu.model == cond].groupby('unit').usual.mean()
        for u in unit_means[cond].index:
            compare(f'{cond} unit {u}', float(unit_means[cond][u]), float(r[u]))
        nll = np.mean([np.mean(np.where(y == 1, np.logaddexp(0, -np.clip(v, -30, 30)), np.logaddexp(0, np.clip(v, -30, 30)))) for v in logits[cond].values()])
        compare(f'{cond} NLL', float(nll), float(rep.loc[cond, 'nll']))
        brier = np.mean([np.mean((1 / (1 + np.exp(-np.clip(v, -30, 30))) - y) ** 2) for v in logits[cond].values()])
        compare(f'{cond} Brier', float(brier), float(rep.loc[cond, 'brier']))
    con = pd.read_csv(V5 / 'results' / f'{dataset}_contrasts.csv')
    for ci, (a, b) in enumerate(PAIRS):
        row = con[(con.a == a) & (con.b == b)].iloc[0]
        common = unit_means[a].index.intersection(unit_means[b].index)
        d = (unit_means[a][common] - unit_means[b][common]).to_numpy()
        rng = np.random.default_rng([SEED_BASE[dataset], ci, 0])
        m = d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1)
        compare(f'{a}-{b} difference', float(d.mean()), float(row.usual_difference))
        compare(f'{a}-{b} interval low', float(np.quantile(m, 0.025)), float(row.usual_ci_lo))
        compare(f'{a}-{b} interval high', float(np.quantile(m, 0.975)), float(row.usual_ci_hi))
    lines.insert(0, f'independent check of selected values in results/{dataset}_summary.csv, _per_unit.csv and _contrasts.csv '
                    f'(the five networks only: usual AUROC, seed-mean per-unit AUROC, NLL and Brier; the five usual-AUROC contrasts '
                    f'with their intervals): {n_compared} values compared, {bad} mismatches (tolerance {TOL:g}). Controls, model '
                    f'intervals, calibration, per-recording/per-task scores, NLL/Brier contrasts and the training table are not '
                    f'covered here.')
    (V5 / 'results' / f'{dataset}_independent_check.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:30]))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main(sys.argv[1])
