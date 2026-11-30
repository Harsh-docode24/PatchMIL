"""Controls of the paper: constant prior, timing only, coverage only, classical features and behaviour.

Commented edition (30 Nov 2026) of ``revision_v5_architecture/src/controls_v5.py``.  The executable code is
identical to the as-run file (``as_run/revision_v5_architecture/src/controls_v5.py``); only comments and docstrings
differ (``verify_same_code.py``).

What this file does (paper: Sec. III, controls paragraph; lower half of Table I; Sec. IV)
------------------------------------------------------------------------------------------
A control is a predictor that does not use a network.  It answers what the label can be predicted from without
the models of the study: nothing (prior), the time of the bag (timing), the amount of usable data (coverage),
simple EEG features of the same bags (classical features) or, for Jin, task performance (behaviour).  Every
control uses the same bags and the same six people-disjoint folds as the networks.  Its classifier (for the
prior: its constant) is fitted on the TRAINING people of a fold only.  The validation people of the fold are not
used for the fit: a control has no epoch to select.  Three Jin controls are standardised beforehand over all
valid probes of a recording and task (see "How the features are standardised" below).
The predictions are scored by ``src/evaluate_v5.py`` exactly like those of the networks (usual AUROC of Eq. 11).

Auditory dataset (code name ``mmn``; protocol M4): 1,496 bags of 22 participants

==================  =============  ===========================================================================
Row of Table I      name in runs/  features
==================  =============  ===========================================================================
Prior               prior          none: one constant per fold
Timing only         timing         minutes since recording start; recording condition (3 indicator columns)
Coverage only       coverage       number of flagged electrodes
Classical features  erp            mean amplitude in 9 scalp regions x eight 50-ms windows, 50-450 ms after the
                                   target trigger (72 features): the "event-related baseline" of the paper
==================  =============  ===========================================================================

Jin (protocol J7): 2,416 probes of 29 identity units

==================  =============  ===========================================================================
Row of Table I      name in runs/  features
==================  =============  ===========================================================================
Prior               prior          none: one constant per fold
Timing only         clock          time since recording start, time since block start, number of the probe in
                                   its block, block number (4 features)
Coverage only       coverage       number of unmasked segments, number of flagged electrodes
Classical features  bag_power      log band power, 9 scalp regions x 5 bands, from the same bags (45 features)
Behaviour           behaviour      response-time and error summaries of the last 32 s (5 features)
(Sec. IV only)      v2_band_power  the band-power features of the v2 stage of this project (45 features)
==================  =============  ===========================================================================

In the code a segment is called an instance and an electrode a channel; the comments below write "segment
(instance)" at first use and "segment" after that.

``v2_band_power`` was not predeclared: it is not in the control table of the protocol (J7), and its score at the
v3 stage was known before the Jin freeze (protocol Addendum 4, item 1).  The paper reports it as such (Sec. IV).

Classifier
----------
L2-penalised logistic regression with the two classes weighted equally (``class_weight='balanced'``) and
C = 45 / number of features.  This is the fixed rule of the earlier stages of this project (C = 1 for 45
features); nothing is tuned.  The prior is the fold's training constant, written as a logit: the mean over the
training people of each person's share of label 1.

How the features are standardised
---------------------------------
* ``coverage`` (both datasets), ``bag_power``, ``timing`` and ``erp``: with the mean and standard deviation of the
  fold's training bags (``scale=True`` in ``fit_predict``).
* ``clock``, ``behaviour`` and ``v2_band_power`` (Jin): z-scored within each recording x task over ALL valid
  probes of that recording, without labels, by the feature code of the earlier stages (``analyze.zscore``), and
  not standardised again (``scale=False``).  This uses no label but it does use the assessment probes' own
  feature values.  The as-run docstring said that all features are standardised with training-part statistics;
  for these three controls that was not so (protocol Addendum 4, item 3).  The paper states it and gives the
  scores with training-only statistics as a post-hoc addition (``src/posthoc_jin_controls_v5.py``).

Record
------
According to the study record, this file was saved after the two freezes of the protocol (17 Nov 2026) and before
any assessment result was read; it is not in the freeze logs (``logs/controls_provenance.txt``; paper Sec. V).

Inputs
------
* ``RUN_MATRIX_MMN.json``, ``RUN_MATRIX_JIN.json``: the folds.
* ``data_mmn.load()``, ``data_jin.load()``: the bags, with the EEG.
* Jin only: ``Jin_gap_check/analyze.py`` and ``Jin_gap_check/raise_signal.py`` (feature code of the v2 stage,
  unchanged) with the feature cache and the behaviour logs they read.  ``Jin_gap_check/`` must lie next to
  ``revision_v5_architecture/``.
* Auditory only: the standard BioSemi-64 electrode positions of MNE.

Outputs
-------
``runs/<dataset>/controls/<name>/predictions.csv``: one row per bag with the columns ``split`` (always
``assessment``), ``item``, ``unit``, ``label`` and ``logit``, the columns that ``evaluate_v5.py`` reads from the
prediction files of the networks.

Run (paths relative to ``revision_v5_architecture/``; the script writes into ``runs/``)::

    python -B src/controls_v5.py            # the auditory dataset, then Jin
    python -B src/controls_v5.py mmn        # one dataset only (mmn or jin)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SRC = Path(__file__).resolve().parent                # revision_v5_architecture/src
V5 = SRC.parent                                      # revision_v5_architecture
sys.path.insert(0, str(SRC))
import data_jin as DJ                     # noqa: E402
import data_mmn as DM                     # noqa: E402

# Frequency bands of the Jin band-power control in Hz; the lower edge is included, the upper edge is not.
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 41)]


def fit_predict(F, ds, folds, scale=True):
    """Fit a logistic regression on the training people of every fold and predict its assessment people.

    Parameters
    ----------
    F : ndarray, (bags, features)
        Feature matrix in the order of ``ds``.  Missing values may be NaN.
    ds : dict
        Bag table of the loader; used are ``y`` (labels 0/1) and ``unit`` (the person of every bag).
    folds : list of dict
        The six folds of the run matrix, each with the unit lists ``train`` and ``assessment``.
    scale : bool
        True: centre and scale every feature with the mean and standard deviation of the fold's training bags.
        False: use the features as they are (they were standardised before; see the module docstring).

    Returns
    -------
    ndarray, (bags,)
        The decision value (logit) of every bag, from the model of the fold that has the bag's person in its
        assessment part.  A higher value means label 1.  Scores are never reversed afterwards.

    Notes
    -----
    A missing value becomes 0 after standardisation, that is the training mean when ``scale`` is True.  If no
    feature varies over the training bags, the fold predicts the constant logit 0 and no model is fitted.
    """
    logit = np.full(len(ds['y']), np.nan)            # NaN marks "not yet predicted"
    for f in folds:
        # bags of the training and of the assessment people of this fold; (bags,) bool each
        tr, te = np.isin(ds['unit'], f['train']), np.isin(ds['unit'], f['assessment'])
        X = F.astype(float).copy()
        if scale:
            # statistics from the training bags only, so that no assessment bag shapes its own features
            mu, sd = np.nanmean(X[tr], axis=0), np.nanstd(X[tr], axis=0)
            X = (X - mu) / np.where(sd > 0, sd, 1.0)                 # a constant feature is only centred
        X[~np.isfinite(X)] = 0.0
        if np.allclose(X[tr].std(axis=0), 0):                        # no variation at all: constant prediction
            logit[te] = 0.0
            continue
        # C = 45 / number of features (C = 1 for 45 features): the fixed rule of the earlier stages, not tuned
        clf = LogisticRegression(C=45.0 / X.shape[1], class_weight='balanced', max_iter=5000).fit(X[tr], ds['y'][tr])
        logit[te] = clf.decision_function(X[te])
    assert np.isfinite(logit).all()                  # no bag is left without a prediction
    return logit


def prior(ds, folds):
    """The constant prior: for every fold one logit, the same for all its assessment bags.

    Parameters
    ----------
    ds : dict
        Bag table; used are ``y`` and ``unit``.
    folds : list of dict
        The six folds (``train``, ``assessment``).

    Returns
    -------
    ndarray, (bags,)
        ``log(rate / (1 - rate))``, where ``rate`` is the mean over the fold's training people of each person's
        share of label 1.

    Notes
    -----
    The networks are trained with a loss in which every training person has the same total weight (Sec. III).
    The constant probability that minimises this loss on the training people is the mean of their label rates,
    not the pooled label rate.  The protocol takes this constant as the reference for NLL and Brier (J7).  Inside
    a cell all bags have the same score, so the usual AUROC of the prior is 0.5 by construction (J7).
    """
    logit = np.full(len(ds['y']), np.nan)
    for f in folds:
        tr, te = np.isin(ds['unit'], f['train']), np.isin(ds['unit'], f['assessment'])
        rate = pd.Series(ds['y'][tr]).groupby(ds['unit'][tr]).mean().mean()      # label rate per person, then mean
        logit[te] = np.log(rate / (1 - rate))
    return logit


def save(name, dataset, ds, logit):
    """Write the predictions of one control to ``runs/<dataset>/controls/<name>/predictions.csv``.

    Parameters
    ----------
    name : str
        Name of the control (the folder name; ``evaluate_v5.py`` lists it as ``control:<name>``).
    dataset : {'jin', 'mmn'}
    ds : dict
        Bag table (``item``, ``unit``, ``y``).
    logit : ndarray, (bags,)
        One logit per bag.

    Notes
    -----
    ``split`` is ``'assessment'`` in every row: each logit comes from the fold that assesses the bag's person.
    """
    out = V5 / 'runs' / dataset / 'controls' / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(split='assessment', item=ds['item'], unit=ds['unit'], label=ds['y'].astype(int), logit=logit)).to_csv(out / 'predictions.csv', index=False)
    print(dataset, name, 'written', flush=True)


def jin():
    """Fit and save the six Jin controls: prior, clock, coverage, bag_power, v2_band_power and behaviour.

    Two sources of features are used.

    * From the bags of this study (``data_jin.load()``): ``coverage`` and ``bag_power``.
    * From the feature code of the v2 stage (``Jin_gap_check/analyze.py``, ``raise_signal.py``), which works on
      its own table of the probes in its feature cache: ``clock``, ``behaviour`` and ``v2_band_power``.  Its rows
      are matched to the bags of this study through ``ds['manifest_row']``; an assertion checks that the labels
      agree.

    Notes
    -----
    The bags are z-scored per electrode within the bag (``data_jin.py``).  The band power of ``bag_power`` is
    therefore power relative to the electrode's standard deviation in that bag, not power in microvolts squared.
    """
    # revision_v3/src is put on the path as well; this function imports nothing from it
    sys.path.insert(0, str(V5.parent / 'revision_v3' / 'src'))
    sys.path.insert(0, str(V5.parent / 'Jin_gap_check'))
    # Jin_gap_check: the feature code of the v2 and v3 stages of this project, unchanged
    import analyze as A                   # noqa: E402
    import raise_signal as R              # noqa: E402
    cfg = json.loads((V5 / 'RUN_MATRIX_JIN.json').read_text())
    ds = DJ.load()                                   # 2,416 bags; ds['X']: (bags, 128, 5 * 256), z-scored per bag
    folds = cfg['splits']['jin']
    # meta: one row per probe of the v2-stage table; f: feature matrices of that stage ('base' = log band power,
    # 9 regions x 5 bands, of the 10 s ending 1 s before the probe); eye is not used here
    meta, f, eye = R.load()
    # behaviour summaries and clock variables of every probe, from the behaviour logs
    bt = R.behaviour_and_time(meta)
    group = meta.group.to_numpy()                    # 'recording/task': features are z-scored inside these groups
    # the probes that set the z-score statistics: features extracted, and at least 31.5 s (A.MIN_HIST_MAIN) of
    # task EEG before the probe, the acceptance rule kept from the earlier stages
    valid = meta.ok.to_numpy(bool) & (meta['hist'].to_numpy() >= A.MIN_HIST_MAIN)
    rows = ds['manifest_row']                        # row of every bag of this study in the v2-stage table
    assert np.array_equal(meta.label.to_numpy()[rows], ds['y']), 'v2 probe table and v5 labels disagree'
    # z-score within recording x task over all valid probes (no labels), then keep the probes of this study.
    # Not training-only statistics: see "How the features are standardised" in the module docstring.
    v2 = lambda F: A.zscore(F, group, valid)[rows]
    # Classical features from the bags of this study: Hann periodogram of every 2-s segment (instance), median
    # over the UNMASKED segments, median over the unflagged electrodes of each region.
    reg, _, _ = A.regions()                          # (128,) region 0..8 of every electrode (3 x 3 scalp thirds)
    win = np.hanning(256)                            # one 2-s segment = 256 samples at 128 Hz
    freqs = np.fft.rfftfreq(256, 1 / 128.0)          # (129,) 0, 0.5, ..., 64 Hz
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS]
    bp = np.empty((len(ds['y']), 9, 5))              # (bags, regions, bands)
    for i in range(0, len(ds['y']), 64):             # in chunks of 64 bags (the spectra of one chunk at a time)
        # (bags, 128, 1280) -> (bags, electrodes, segments, samples) = (b, 128, 5, 256)
        x = ds['X'][i:i + 64].astype(np.float32).reshape(-1, 128, 5, 256)
        p = np.abs(np.fft.rfft(x * win, axis=3)) ** 2                    # power spectrum: (b, 128, 5, 129)
        # mean power of the frequency bins of every band: (bags, electrodes, segments, bands) = (b, 128, 5, 5)
        b = np.stack([p[..., m].mean(axis=3) for m in masks], axis=3)
        ok = ds['instance_ok'][i:i + 64][:, None, :, None]               # (b, 1, 5, 1) True = unmasked
        b = np.where(ok, b, np.nan)                  # masked segments hold zeros in the bag: leave them out
        lp = np.log10(np.nanmedian(b, axis=2) + 1e-12)                   # median over segments: (b, 128, 5)
        lp[ds['bad'][i:i + 64]] = np.nan             # flagged electrodes hold zeros in the bag: leave them out
        # median over the electrodes of every region: (b, 9, 5)
        bp[i:i + 64] = np.stack([np.nanmedian(lp[:, reg == r], axis=1) for r in range(9)], axis=1)
    # name -> (feature matrix, scale).  scale=False for the three matrices that v2() has already z-scored.
    #   clock          t0 (probe time on the recording's clock, s), time since block start (s), number of the
    #                  probe in its block, block number
    #   coverage       unmasked segments of the bag (1..5), flagged electrodes of the probe
    #   bag_power      (bags, 45), region-major
    #   v2_band_power  the 45 'base' features of the v2 stage (not predeclared; protocol Addendum 4)
    #   behaviour      responses of the last 32 s before the probe: mean and SD of the log response time, error
    #                  rate, log response time of the last trial with one, error on the last trial
    feats = {'clock': (v2(np.column_stack([meta['t0'].to_numpy(), bt.since_block_start, bt.probe_in_block, bt.block_no]).astype(float)), False),
             'coverage': (np.column_stack([ds['n_valid'], ds['n_bad']]).astype(float), True),
             'bag_power': (bp.reshape(len(ds['y']), 45), True),
             'v2_band_power': (v2(f['base']), False),
             'behaviour': (v2(bt[['mean_rt', 'sd_rt', 'err_rate', 'last_rt', 'last_err']].to_numpy(float)), False)}
    save('prior', 'jin', ds, prior(ds, folds))
    for name, (F, scale) in feats.items():
        save(name, 'jin', ds, fit_predict(F, ds, folds, scale))


def mmn_regions():
    """Assign each of the 64 electrodes of the auditory dataset to one of nine scalp regions.

    Returns
    -------
    ndarray of int, (64,)
        Region index ``3 * ap + lr`` in the electrode order of the bags (``mmn_bags.BIOSEMI64``).  ``ap`` is the
        third of the electrodes along the posterior-anterior axis (0 = posterior, 2 = anterior) and ``lr`` the
        third along the left-right axis (0 = left, 2 = right).

    Notes
    -----
    The positions are the standard BioSemi-64 positions of MNE, not digitised positions of the participants.
    The thirds are cut at the 1/3 and 2/3 quantiles of the coordinate, as in ``analyze.regions`` for Jin.
    """
    import mne
    pos = mne.channels.make_standard_montage('biosemi64').get_positions()['ch_pos']
    import mmn_bags as MB                 # noqa: E402
    xy = np.array([pos[c] for c in MB.BIOSEMI64])    # (64, 3) coordinates; column 0 = left-right, 1 = back-front
    ap = np.digitize(xy[:, 1], np.quantile(xy[:, 1], [1 / 3, 2 / 3]))
    lr = np.digitize(xy[:, 0], np.quantile(xy[:, 0], [1 / 3, 2 / 3]))
    return ap * 3 + lr


def mmn():
    """Fit and save the four controls of the auditory dataset: prior, timing, coverage and erp.

    Notes
    -----
    * ``erp`` is the event-related baseline of the paper (Table I, "Classical features": 0.766).  It takes the
      mean amplitude after the target trigger from the same bags that the networks see, so its amplitudes are in
      units of the per-electrode z-score of the bag, not in microvolts.  The windows are counted from the
      trigger; the sound starts about 0.10 s later (Sec. III).
    * ``timing`` is coarse on purpose: minutes since the start of the recording and the recording condition.  All
      participants hear the same sequence in a condition, so an exact position in the sequence would act as a
      lookup of the label (protocol M4).
    * ``coverage`` is the number of flagged electrodes.  It is constant within a recording, so it cannot rank
      bags within a cell (protocol M4: reported for completeness).  There are no masked segments in this dataset.
    """
    cfg = json.loads((V5 / 'RUN_MATRIX_MMN.json').read_text())
    ds = DM.load()                                   # 1,496 bags; ds['X']: (bags, 64, 5 * 256), z-scored per bag
    folds = cfg['splits']['mmn']
    reg = mmn_regions()                              # (64,) region 0..8 of every electrode
    start = 4 * 256                                  # the target starts the last segment (instance)
    # start = sample 1024 = 8 s into the 10-s bag at 128 Hz: the target trigger, the start of the last segment.
    # Eight windows of 50 ms from 50 to 450 ms after it; the edges are rounded to whole samples (7.8 ms each),
    # which gives windows of 6 or 7 samples, from sample 1030 up to sample 1081.
    wins = [(start + int(round((0.05 + 0.05 * k) * 128)), start + int(round((0.10 + 0.05 * k) * 128))) for k in range(8)]
    x = ds['X'].astype(np.float32)                   # (bags, 64, 1280)
    x[ds['bad']] = np.nan                            # flagged electrodes hold zeros in the bag: leave them out
    # mean over the unflagged electrodes of a region and the samples of a window: (bags, 9 regions, 8 windows)
    erp = np.stack([np.stack([np.nanmean(x[:, reg == r, a:b], axis=(1, 2)) for a, b in wins], axis=1) for r in range(9)], axis=1)
    # recording condition as three 0/1 columns (tones, natural sounds, scrambled sounds): (bags, 3)
    rec = pd.get_dummies(pd.Categorical(ds['task'], categories=['as', 'ac', 'ascr'])).to_numpy(float)
    # name -> (feature matrix, scale): all three are standardised with the training bags of the fold
    feats = {'timing': (np.column_stack([ds['target_time_s'] / 60.0, rec]), True),       # minutes; (bags, 4)
             'coverage': (ds['n_bad'][:, None].astype(float), True),                     # (bags, 1)
             'erp': (erp.reshape(len(ds['y']), 72), True)}                               # (bags, 72), region-major
    save('prior', 'mmn', ds, prior(ds, folds))
    for name, (F, scale) in feats.items():
        save(name, 'mmn', ds, fit_predict(F, ds, folds, scale))


if __name__ == '__main__':
    # without arguments both datasets are run, the auditory one first
    which = sys.argv[1:] or ['mmn', 'jin']
    if 'mmn' in which:
        mmn()
    if 'jin' in which:
        jin()
