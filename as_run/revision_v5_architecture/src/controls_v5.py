"""Controls of the v5 comparison (RECONSTRUCTION_PROTOCOL.md J7 and M4), fitted on the TRAINING part of each frozen fold.

Jin  prior, clock (timing), coverage, bag_power (classical EEG from the v5 bags, unmasked instances only),
     v2_band_power and behaviour (the v3 feature definitions, re-used through revision_v3 / Jin_gap_check code)
MMN  prior, timing (coarse: minutes since recording start + recording type), coverage, erp (9 regions x 8 windows of
     50 ms from 50 to 450 ms after the target, from the v5 bags)
Classifier: L2 logistic regression, class_weight='balanced', C = 45 / number of features (v3 rule); features
standardised with training-part statistics.  Prior: the fold's training constant (mean over training units of each
unit's label rate), as a logit.

Run:  python src/controls_v5.py   ->  runs/<dataset>/controls/<name>/predictions.csv (format of the neural fits)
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
import data_jin as DJ                     # noqa: E402
import data_mmn as DM                     # noqa: E402

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 41)]


def fit_predict(F, ds, folds, scale=True):
    logit = np.full(len(ds['y']), np.nan)
    for f in folds:
        tr, te = np.isin(ds['unit'], f['train']), np.isin(ds['unit'], f['assessment'])
        X = F.astype(float).copy()
        if scale:
            mu, sd = np.nanmean(X[tr], axis=0), np.nanstd(X[tr], axis=0)
            X = (X - mu) / np.where(sd > 0, sd, 1.0)
        X[~np.isfinite(X)] = 0.0
        if np.allclose(X[tr].std(axis=0), 0):                                    # no variation at all: constant prediction
            logit[te] = 0.0
            continue
        clf = LogisticRegression(C=45.0 / X.shape[1], class_weight='balanced', max_iter=5000).fit(X[tr], ds['y'][tr])
        logit[te] = clf.decision_function(X[te])
    assert np.isfinite(logit).all()
    return logit


def prior(ds, folds):
    logit = np.full(len(ds['y']), np.nan)
    for f in folds:
        tr, te = np.isin(ds['unit'], f['train']), np.isin(ds['unit'], f['assessment'])
        rate = pd.Series(ds['y'][tr]).groupby(ds['unit'][tr]).mean().mean()
        logit[te] = np.log(rate / (1 - rate))
    return logit


def save(name, dataset, ds, logit):
    out = V5 / 'runs' / dataset / 'controls' / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(split='assessment', item=ds['item'], unit=ds['unit'], label=ds['y'].astype(int), logit=logit)).to_csv(out / 'predictions.csv', index=False)
    print(dataset, name, 'written', flush=True)


def jin():
    sys.path.insert(0, str(V5.parent / 'revision_v3' / 'src'))
    sys.path.insert(0, str(V5.parent / 'Jin_gap_check'))
    import analyze as A                   # noqa: E402  (Jin_gap_check, v2/v3 feature code, unchanged)
    import raise_signal as R              # noqa: E402
    cfg = json.loads((V5 / 'RUN_MATRIX_JIN.json').read_text())
    ds = DJ.load()
    folds = cfg['splits']['jin']
    meta, f, eye = R.load()
    bt = R.behaviour_and_time(meta)
    group = meta.group.to_numpy()
    valid = meta.ok.to_numpy(bool) & (meta['hist'].to_numpy() >= A.MIN_HIST_MAIN)
    rows = ds['manifest_row']
    assert np.array_equal(meta.label.to_numpy()[rows], ds['y']), 'v2 probe table and v5 labels disagree'
    v2 = lambda F: A.zscore(F, group, valid)[rows]
    # classical EEG from the v5 bags: Hann periodogram per 2-s instance, median over UNMASKED instances, median over the good channels of each region
    reg, _, _ = A.regions()
    win = np.hanning(256)
    freqs = np.fft.rfftfreq(256, 1 / 128.0)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS]
    bp = np.empty((len(ds['y']), 9, 5))
    for i in range(0, len(ds['y']), 64):
        x = ds['X'][i:i + 64].astype(np.float32).reshape(-1, 128, 5, 256)
        p = np.abs(np.fft.rfft(x * win, axis=3)) ** 2
        b = np.stack([p[..., m].mean(axis=3) for m in masks], axis=3)                 # (bags, channels, instances, bands)
        ok = ds['instance_ok'][i:i + 64][:, None, :, None]
        b = np.where(ok, b, np.nan)
        lp = np.log10(np.nanmedian(b, axis=2) + 1e-12)
        lp[ds['bad'][i:i + 64]] = np.nan
        bp[i:i + 64] = np.stack([np.nanmedian(lp[:, reg == r], axis=1) for r in range(9)], axis=1)
    feats = {'clock': (v2(np.column_stack([meta['t0'].to_numpy(), bt.since_block_start, bt.probe_in_block, bt.block_no]).astype(float)), False),
             'coverage': (np.column_stack([ds['n_valid'], ds['n_bad']]).astype(float), True),
             'bag_power': (bp.reshape(len(ds['y']), 45), True),
             'v2_band_power': (v2(f['base']), False),
             'behaviour': (v2(bt[['mean_rt', 'sd_rt', 'err_rate', 'last_rt', 'last_err']].to_numpy(float)), False)}
    save('prior', 'jin', ds, prior(ds, folds))
    for name, (F, scale) in feats.items():
        save(name, 'jin', ds, fit_predict(F, ds, folds, scale))


def mmn_regions():
    import mne
    pos = mne.channels.make_standard_montage('biosemi64').get_positions()['ch_pos']
    import mmn_bags as MB                 # noqa: E402
    xy = np.array([pos[c] for c in MB.BIOSEMI64])
    ap = np.digitize(xy[:, 1], np.quantile(xy[:, 1], [1 / 3, 2 / 3]))
    lr = np.digitize(xy[:, 0], np.quantile(xy[:, 0], [1 / 3, 2 / 3]))
    return ap * 3 + lr


def mmn():
    cfg = json.loads((V5 / 'RUN_MATRIX_MMN.json').read_text())
    ds = DM.load()
    folds = cfg['splits']['mmn']
    reg = mmn_regions()
    start = 4 * 256                                                                 # the target starts the last instance
    wins = [(start + int(round((0.05 + 0.05 * k) * 128)), start + int(round((0.10 + 0.05 * k) * 128))) for k in range(8)]
    x = ds['X'].astype(np.float32)
    x[ds['bad']] = np.nan
    erp = np.stack([np.stack([np.nanmean(x[:, reg == r, a:b], axis=(1, 2)) for a, b in wins], axis=1) for r in range(9)], axis=1)
    rec = pd.get_dummies(pd.Categorical(ds['task'], categories=['as', 'ac', 'ascr'])).to_numpy(float)
    feats = {'timing': (np.column_stack([ds['target_time_s'] / 60.0, rec]), True),
             'coverage': (ds['n_bad'][:, None].astype(float), True),
             'erp': (erp.reshape(len(ds['y']), 72), True)}
    save('prior', 'mmn', ds, prior(ds, folds))
    for name, (F, scale) in feats.items():
        save(name, 'mmn', ds, fit_predict(F, ds, folds, scale))


if __name__ == '__main__':
    which = sys.argv[1:] or ['mmn', 'jin']
    if 'mmn' in which:
        mmn()
    if 'jin' in which:
        jin()
