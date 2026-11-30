"""Scores, contrasts and training diagnostics of the frozen v5 comparison (RECONSTRUCTION_PROTOCOL.md J8, M4).
Reads saved predictions only; refits nothing.  A condition enters the tables only with all of its fits; missing or
failed fits are listed, never dropped silently.

Run:  python src/evaluate_v5.py jin|mmn   ->  results/<dataset>_*.csv, results/<dataset>_report.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

SRC = Path(__file__).resolve().parent
V5 = SRC.parent
sys.path.insert(0, str(SRC))
MIN_PER_CLASS = 4
CONTRASTS = [('A_full', 'B_mean', 'PRIMARY: full aggregator minus mean pooling (A - B)'),
             ('A_full', 'D_nophase', 'phase within PatchMIL (A - D)'),
             ('A_full', 'C_attention', 'relation blocks minus gated attention (A - C)'),
             ('C_attention', 'B_mean', 'gated attention minus mean pooling (C - B)'),
             ('A_full', 'E_eegnet', 'complete systems (A - E)')]
SEED_BASE = {'jin': 20261117, 'mmn': 20261118}
N_BOOT = 10000


def load(dataset):
    cfg = json.loads((V5 / f'RUN_MATRIX_{dataset.upper()}.json').read_text())
    if dataset == 'jin':
        import data_jin as D
        ds = D.load(with_eeg=False)
    else:
        import data_mmn as D
        ds = D.load(with_eeg=False)
    return cfg, ds, cfg['splits'][dataset]


def usual(logit, ds, m=None):
    """AUROC inside each cell (>= 4 of each class), mean over a unit's cells, then over units.  Returns (score, per-unit Series, per-cell Series)."""
    m = np.ones(len(logit), bool) if m is None else m
    cells = {}
    for c in np.unique(ds['cell'][m]):
        k = m & (ds['cell'] == c)
        y = ds['y'][k]
        if (y == 1).sum() >= MIN_PER_CLASS and (y == 0).sum() >= MIN_PER_CLASS:
            cells[c] = roc_auc_score(y, logit[k])
    cell = pd.Series(cells, dtype=float)
    unit = cell.groupby(cell.index.str.split('/').str[0]).mean()
    return float(unit.mean()) if len(unit) else float('nan'), unit, cell


def calibration(logit, y, steps=100):
    p = expit(np.clip(logit, -30, 30))
    bins = np.clip((p * 10).astype(int), 0, 9)
    gap = float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins)))
    if np.std(logit) <= 1e-9:
        return gap, np.nan, np.nan
    A = np.column_stack([np.ones_like(logit), logit])
    beta = np.zeros(2)
    for _ in range(steps):
        q = expit(A @ beta)
        step = np.linalg.solve((A * (q * (1 - q))[:, None]).T @ A + 1e-12 * np.eye(2), A.T @ (y - q))
        beta += step
        if np.abs(step).max() < 1e-12:
            break
    return gap, float(beta[1]), float(beta[0])


def probe_losses(logit, y):
    z = np.clip(logit, -30, 30)
    return np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z)), (expit(z) - y) ** 2


def all_scores(logit, ds, dataset):
    sc, unit, cell = usual(logit, ds)
    nll, sq = probe_losses(logit, ds['y'])
    gap, slope, icpt = calibration(logit, ds['y'])
    out = dict(usual=sc, units_in_usual=int(len(unit)), cells_in_usual=int(len(cell)), nll=float(nll.mean()), brier=float(sq.mean()),
               reliability_gap=gap, calibration_slope=slope, calibration_intercept=icpt)
    for t in np.unique(ds['task']):
        out[f'usual_{t}'] = float(cell[cell.index.str.endswith('/' + t)].groupby(lambda c: c.split('/')[0]).mean().mean())
    if dataset == 'jin':
        sys.path.insert(0, str(V5.parent / 'revision_v3' / 'src'))
        import scoring as S                                                    # v3 mirror-balanced scores, unchanged
        w, x = S.balanced(logit, ds, 'W'), S.balanced(logit, ds, 'X')
        out.update(W=w, X=x, T=S.A_W * w + (1 - S.A_W) * x)
        for sess in np.unique(ds['session']):
            out[f'usual_session{sess}'] = usual(logit, ds, ds['session'] == sess)[0]
    return out, unit


def read_runs(dataset, cfg, ds, splits):
    where = pd.Series(np.arange(len(ds['item'])), index=ds['item'])
    logits, fits, missing = {}, [], []
    runs = V5 / 'runs' / dataset
    for cond in cfg['conditions']:
        for seed in cfg['seeds']:
            vec, ok = np.full(len(ds['item']), np.nan), True
            for s in splits:
                d = runs / cond / f"{s['split']}_seed{seed}"
                if not (d / 'complete.json').exists():
                    ok = False
                    missing.append(dict(condition=cond, split=s['split'], seed=seed))
                    continue
                rec = json.loads((d / 'complete.json').read_text())
                assert not rec.get('diagnostic_only'), d
                fits.append(rec)
                p = pd.read_csv(d / 'predictions.csv', float_precision='round_trip')
                p = p[p.split == 'assessment']
                pos = where.reindex(p.item).to_numpy()
                assert not np.isnan(pos).any(), f'{d}: unknown item'
                pos = pos.astype(int)
                assert np.array_equal(ds['y'][pos], p.label.to_numpy()), f'{d}: labels differ'
                assert set(p.unit) <= set(s['assessment']) and np.array_equal(ds['unit'][pos], p.unit.to_numpy()), f'{d}: unit outside the fold'
                assert np.isnan(vec[pos]).all(), f'{d}: item assessed twice'
                vec[pos] = p.logit.to_numpy()
            if ok:
                assert np.isfinite(vec).all(), f'{cond} seed {seed}: items without prediction'
                logits.setdefault(cond, {})[seed] = vec
    for d in sorted((runs / 'controls').glob('*/predictions.csv')):
        p = pd.read_csv(d, float_precision='round_trip').set_index('item').reindex(ds['item'])
        assert np.array_equal(p.label.to_numpy(), ds['y']) and np.isfinite(p.logit).all()
        logits[f'control:{d.parent.name}'] = {0: p.logit.to_numpy()}
    return logits, pd.DataFrame(fits), pd.DataFrame(missing)


def histories(dataset, cfg, splits):
    rows = []
    for cond in cfg['conditions']:
        for seed in cfg['seeds']:
            for s in splits:
                d = V5 / 'runs' / dataset / cond / f"{s['split']}_seed{seed}"
                if (d / 'history.csv').exists():
                    h = pd.read_csv(d / 'history.csv')
                    h.insert(0, 'condition', cond)
                    h.insert(1, 'split', s['split'])
                    h.insert(2, 'seed', seed)
                    rows.append(h)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def bootstrap_mean(values, rng, n=N_BOOT):
    v = np.asarray(values, float)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def bootstrap_ratio(num, den, rng, n=N_BOOT):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng.integers(0, len(num), (n, len(num)))
    r = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def main(dataset):
    out = V5 / 'results'
    out.mkdir(exist_ok=True)
    cfg, ds, splits = load(dataset)
    lines = []

    def say(s=''):
        print(s, flush=True)
        lines.append(s)

    logits, fits, missing = read_runs(dataset, cfg, ds, splits)
    need = len(cfg['seeds']) * len(splits)
    say(f'== {dataset}: {len(ds["y"])} bags ({int(ds["y"].sum())} label 1), {len(set(ds["unit"]))} units; fits complete {len(fits)} of {need * len(cfg["conditions"])} ==')
    if len(missing):
        say('missing fits:\n' + missing.to_string(index=False))
    ledger = [json.loads(l) for l in (V5 / 'runs' / dataset / 'ledger.jsonl').read_text().splitlines()] if (V5 / 'runs' / dataset / 'ledger.jsonl').exists() else []
    failed = [e for e in ledger if e.get('status') == 'FAILED']
    say(f'failed attempts recorded in the ledger: {len(failed)}' + ''.join(f"\n   {e['condition']} {e['split']} seed {e['seed']} attempt {e['attempt']}: {e['error']}" for e in failed))

    # training diagnostics
    if len(fits):
        tr = fits.groupby('condition').agg(fits=('seed', 'size'), selected_epoch_median=('selected_epoch', 'median'), selected_epoch_min=('selected_epoch', 'min'),
                                           selected_epoch_max=('selected_epoch', 'max'), train_usual_auroc_at_selected=('train_usual_auroc_at_selected', 'mean'),
                                           train_usual_auroc_last=('train_usual_auroc_last', 'mean'), validation_usual_auroc_at_selected=('validation_usual_auroc_at_selected', 'mean'),
                                           train_loss_at_selected=('train_loss_at_selected', 'mean'), train_loss_last=('train_loss_last', 'mean'),
                                           minutes_per_fit=('seconds', lambda s: s.mean() / 60), total_hours=('seconds', lambda s: s.sum() / 3600),
                                           peak_gpu_memory_mb=('peak_gpu_memory_mb', 'max'), replay_max_abs_difference=('replay_max_abs_difference', 'max'))
        say('\n== training diagnostics (means over fits; training AUROC = eval-mode usual AUROC on the training units) ==')
        say(tr.round(3).to_string())
        tr.to_csv(out / f'{dataset}_training.csv')
        fits.to_csv(out / f'{dataset}_fits.csv', index=False)
        h = histories(dataset, cfg, splits)
        h.to_csv(out / f'{dataset}_histories.csv', index=False)

    # scores
    rows, per_unit, long = [], [], []
    units = {}
    for model, by in logits.items():
        ss = []
        for seed, vec in by.items():
            sc, unit = all_scores(vec, ds, dataset)
            ss.append(sc)
            rows.append(dict(model=model, seed=seed, **sc))
            per_unit += [dict(model=model, seed=seed, unit=u, usual=v) for u, v in unit.items()]
            long.append(pd.DataFrame(dict(item=ds['item'], unit=ds['unit'], task=ds['task'], label=ds['y'].astype(int), model=model, seed=seed, logit=vec)))
        units[model] = pd.DataFrame(per_unit).query('model == @model').groupby('unit').usual.mean()       # seeds averaged inside each unit
    by_seed = pd.DataFrame(rows)
    pu = pd.DataFrame(per_unit)
    summ = []
    rng0 = np.random.default_rng([SEED_BASE[dataset], 99, 0])
    for model, g in by_seed.groupby('model', sort=False):
        u = units[model]
        lo, hi = bootstrap_mean(u.to_numpy(), rng0)
        r = dict(model=model, seeds=len(g), usual_seed_mean_of_units=float(u.mean()), usual_ci_lo=lo, usual_ci_hi=hi, units_above_half=int((u > 0.5).sum()), units=int(len(u)),
                 usual_sd_over_seeds=float(g.usual.std(ddof=0)))
        for k in [c for c in g.columns if c not in ('model', 'seed')]:
            r[k] = float(g[k].mean())
        summ.append(r)
    summ = pd.DataFrame(summ).set_index('model')
    say('\n== scores (usual: per-unit AUROC averaged over seeds, then over units; interval: 10,000 unit resamples, predictions held fixed) ==')
    cols = ['usual_seed_mean_of_units', 'usual_ci_lo', 'usual_ci_hi', 'units_above_half', 'units', 'usual_sd_over_seeds', 'nll', 'brier', 'reliability_gap', 'calibration_slope'] + \
           [c for c in summ.columns if c.startswith('usual_') and c not in ('usual_seed_mean_of_units', 'usual_ci_lo', 'usual_ci_hi', 'usual_sd_over_seeds')] + \
           [c for c in ('W', 'X', 'T') if c in summ.columns]
    say(summ[cols].round(3).to_string())

    # paired contrasts
    say('\n== paired contrasts (per-unit difference of seed-mean AUROC; NLL/Brier as ratios of per-unit sums; descriptive intervals, no p-values) ==')
    con = []
    for ci, (a, b, label) in enumerate(CONTRASTS):
        if a not in logits or b not in logits:
            say(f'{label}: not available (missing fits)')
            continue
        common = units[a].index.intersection(units[b].index)
        d = (units[a][common] - units[b][common]).to_numpy()
        lo, hi = bootstrap_mean(d, np.random.default_rng([SEED_BASE[dataset], ci, 0]))
        row = dict(contrast=label, a=a, b=b, usual_difference=float(d.mean()), usual_ci_lo=lo, usual_ci_hi=hi, units=len(d), units_positive=int((d > 0).sum()))
        for si, metric in ((1, 'nll'), (2, 'brier')):
            la = np.mean([probe_losses(v, ds['y'])[si - 1] for v in logits[a].values()], axis=0)
            lb = np.mean([probe_losses(v, ds['y'])[si - 1] for v in logits[b].values()], axis=0)
            per = pd.DataFrame(dict(unit=ds['unit'], d=la - lb)).groupby('unit').d.agg(['sum', 'size'])
            row[f'{metric}_difference'] = float(per['sum'].sum() / per['size'].sum())
            row[f'{metric}_ci_lo'], row[f'{metric}_ci_hi'] = bootstrap_ratio(per['sum'], per['size'], np.random.default_rng([SEED_BASE[dataset], ci, si]))
        con.append(row)
        say(f'{label:60s} usual {row["usual_difference"]:+.3f} [{lo:+.3f}, {hi:+.3f}] ({row["units_positive"]}/{len(d)} units positive)   '
            f'NLL {row["nll_difference"]:+.4f} [{row["nll_ci_lo"]:+.4f}, {row["nll_ci_hi"]:+.4f}]   Brier {row["brier_difference"]:+.4f}')
    by_seed.to_csv(out / f'{dataset}_scores_by_seed.csv', index=False)
    summ.to_csv(out / f'{dataset}_summary.csv')
    pu.to_csv(out / f'{dataset}_per_unit.csv', index=False)
    pd.DataFrame(con).to_csv(out / f'{dataset}_contrasts.csv', index=False)
    if long:
        pd.concat(long).to_csv(out / f'{dataset}_per_item_predictions.csv', index=False)
    (out / f'{dataset}_report.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
