"""Scores of the paper from saved predictions: usual AUROC, contrasts, intervals, NLL, Brier, calibration.

Commented edition (30 Nov 2026) of ``revision_v5_architecture/src/evaluate_v5.py``.  The executable code is
identical to the as-run file (``as_run/revision_v5_architecture/src/evaluate_v5.py``); only comments and docstrings
differ (``verify_same_code.py``).

What this file does (paper: Sec. III "Splits and metric", Eq. 11, Table I, Sec. IV)
------------------------------------------------------------------------------------
It scores one dataset: the auditory dataset (code name ``mmn``; auditory change versus repetition) or Jin (mind
wandering).  It reads the saved predictions of the fits and of the controls and refits nothing.

1. The usual AUROC (Eq. 11; ``usual``).  A bag is ranked only against bags of its own cell.  A cell is one
   participant's recording (auditory) or one identity unit's task, pooled over sessions (Jin).  The AUROC is
   computed inside every cell that has at least four bags of each class, averaged over the cells of a person and
   then over people.
2. Seed averaging.  The per-person AUROCs of the three seeds are averaged before anything is compared.  Seeds,
   folds and bags are never counted as additional people.
3. Paired contrasts (``CONTRASTS``).  Per-person differences of the seed-mean AUROC; the primary contrast is
   A - B, full PatchMIL (condition A) minus the same encoder design with mean pooling.
4. Descriptive intervals.  Percentile intervals (2.5 %, 97.5 %) from 10,000 resamples of people, with the
   predictions held fixed.  These bootstrap intervals are descriptive, not tests.  No p-value is computed here;
   the label-shuffle p-values of the earlier stages stay withdrawn and are not computed.
5. Probability scores over all bags: negative log-likelihood (NLL), Brier score, a ten-bin reliability gap, and
   the slope and intercept of a logistic recalibration.
6. Jin only: the usual AUROC per session, and the mirror-balanced scores W, X and T = 0.556 W + 0.444 X (end of
   Sec. III), computed by the unchanged v3-stage code ``revision_v3/src/scoring.py``.  The mirror-balanced scores
   cancel only clock effects that are additive in block and position.  Their coverage (926 probes of 26 units) is
   not computed here but by ``src/jin_balanced_coverage_v5.py`` (protocol Addendum 4, item 2).
7. Training diagnostics: kept epoch, training fit and run time per condition, from the records of the fits.

The metric, the contrasts, the intervals of the contrasts and their random generators are those of the study
protocol (Part J, Sec. J8, for Jin; Part M, Sec. M4, for the auditory dataset), which was fixed before any
assessment in this study.  The intervals of the single models (Table I) use one further generator, which J8 and
M4 do not name; it is recorded in Addendum 4, item 4, written after the results had been seen.

Scores are never reversed: a logit is used as the fit wrote it, and a higher logit always means label 1 (change;
mind wandering).  An AUROC below 0.5 is reported as it is.

Words used in the code
----------------------
unit      the person: a participant (auditory, 22) or an identity unit (Jin, 29; participant codes 26 and 27 are
          one unit).  Folds are disjoint in units.
cell      ``'<unit>/<task>'``.  ``task`` is the recording condition ``as``, ``ac`` or ``ascr`` (auditory) or the
          task ``sart`` or ``vs`` (Jin).
item      the identifier of a bag.  A Jin bag belongs to one thought probe, so Jin comments also say "probe".
model     a condition (``A_full`` ... ``E_eegnet``) or a control (``control:<name>``).

Where Table I comes from
------------------------
``results/<dataset>_summary.csv``: AUROC = ``usual_seed_mean_of_units``; interval = ``usual_ci_lo``,
``usual_ci_hi``; people above 0.5 = ``units_above_half`` of ``units``; NLL = ``nll``; Brier = ``brier``.
The contrasts of Sec. IV are in ``results/<dataset>_contrasts.csv``.

Record
------
This script is not in the freeze logs (noted in ``audit/JIN_AUDIT_20261119.md``).  Its file in the study folder
is dated 17 Nov 2026, 18:40: after the two freezes of that day and before the first look at any assessment result
(18 Nov 2026, 00:10; ``logs/mmn_results_first_seen.txt``).  A file date alone does not prove the content.

Inputs
------
* ``RUN_MATRIX_<DATASET>.json``: conditions, seeds and the six people-disjoint folds.
* ``data_jin.load(with_eeg=False)`` or ``data_mmn.load(with_eeg=False)``: labels and structure of the bags.
* ``runs/<dataset>/<condition>/<fold>_seed<k>/``: ``complete.json``, ``predictions.csv``, ``history.csv``.
* ``runs/<dataset>/controls/<name>/predictions.csv`` (written by ``src/controls_v5.py``).
* ``runs/<dataset>/ledger.jsonl``: the log of all fit attempts, read for failed attempts.

Outputs (all in ``results/``)
-----------------------------
``<dataset>_training.csv``, ``_fits.csv``, ``_histories.csv`` (training diagnostics); ``_scores_by_seed.csv``,
``_summary.csv``, ``_per_unit.csv``, ``_contrasts.csv``, ``_per_item_predictions.csv`` (scores); and
``_report.txt``, the text that is also printed.

A seed of a condition enters the score tables only when all six of its folds are complete; the training
diagnostics list every completed fit.  Missing and failed fits are listed in the report, never dropped silently.
In the study all 180 fits completed.

Run (paths relative to ``revision_v5_architecture/``; the script writes into its ``results/``)::

    python -B src/evaluate_v5.py mmn
    python -B src/evaluate_v5.py jin

The Jin scores also need ``revision_v3/src/scoring.py`` and ``Jin_gap_check/clock_proof.py`` next to
``revision_v5_architecture/``.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

SRC = Path(__file__).resolve().parent                # revision_v5_architecture/src
V5 = SRC.parent                                      # revision_v5_architecture
sys.path.insert(0, str(SRC))                         # so that data_jin and data_mmn can be imported in load()

# A cell enters the usual AUROC only with at least 4 bags of each class (Eq. 11; protocol J8 and M4).
MIN_PER_CLASS = 4

# The five predeclared paired contrasts (protocol J8 and M4): (model a, model b, label); the score is a - b.
# The first is the primary contrast of the paper.  The position in this list is the "contrast index" in the seed
# of the bootstrap generator, so the order must not change.
CONTRASTS = [('A_full', 'B_mean', 'PRIMARY: full aggregator minus mean pooling (A - B)'),
             ('A_full', 'D_nophase', 'phase within PatchMIL (A - D)'),
             ('A_full', 'C_attention', 'relation blocks minus gated attention (A - C)'),
             ('C_attention', 'B_mean', 'gated attention minus mean pooling (C - B)'),
             ('A_full', 'E_eegnet', 'complete systems (A - E)')]

# First entry of the bootstrap generator seed, numpy.random.default_rng([base, contrast index, score index]),
# as fixed in the protocol (J8: 20261117 for Jin; M4: 20261118 for the auditory dataset).
SEED_BASE = {'jin': 20261117, 'mmn': 20261118}

# Number of resamples of people for every interval (protocol J8; paper Sec. III: "10,000 resamples of people").
N_BOOT = 10000


def load(dataset):
    """Read the run matrix and the bag table of one dataset.

    Parameters
    ----------
    dataset : {'jin', 'mmn'}
        ``'mmn'`` is the code name of the auditory dataset.

    Returns
    -------
    cfg : dict
        The frozen run matrix (``RUN_MATRIX_JIN.json`` or ``RUN_MATRIX_MMN.json``).  Used here: ``conditions``
        (A_full ... E_eegnet), ``seeds`` (0, 1, 2) and ``splits``.
    ds : dict
        The loader's dictionary without the EEG (``with_eeg=False``): one entry per bag, in the loader's order.
        Used here: ``y`` (labels 0/1), ``unit``, ``cell``, ``task``, ``item`` and, for Jin,
        ``session`` and the block and position columns that the mirror-balanced scores need.
    splits : list of dict
        The six folds: ``split`` (name ``fold0`` ... ``fold5``) and the unit lists ``train``, ``validation`` and
        ``assessment``.
    """
    cfg = json.loads((V5 / f'RUN_MATRIX_{dataset.upper()}.json').read_text())
    if dataset == 'jin':
        import data_jin as D
        ds = D.load(with_eeg=False)
    else:
        import data_mmn as D
        ds = D.load(with_eeg=False)
    return cfg, ds, cfg['splits'][dataset]


def usual(logit, ds, m=None):
    """The usual AUROC (paper Eq. 11): AUROC inside each cell, mean over a person's cells, then over people.

    Parameters
    ----------
    logit : ndarray, (bags,)
        One score per bag, in the order of ``ds``.  Only the ranking inside a cell matters.
    ds : dict
        Bag table with ``cell`` (``'<unit>/<task>'``) and ``y`` (0/1).
    m : bool ndarray, (bags,), optional
        Restricts the score to a subset of the bags (used for the per-session scores of Jin).  Default: all bags.

    Returns
    -------
    score : float
        Mean over people of the person's mean cell AUROC; NaN if no cell can be scored.
    unit : pandas.Series
        The AUROC of every person that has at least one scored cell (index: unit).
    cell : pandas.Series
        The AUROC of every scored cell (index: cell name).

    Notes
    -----
    A cell is scored only if it holds at least ``MIN_PER_CLASS`` = 4 bags of each class.  Whether a cell is scored
    depends on the labels alone, never on the scores, so every model is scored on the same cells and people.  A
    person without a scored cell is absent from the mean: for Jin 27 of the 29 units enter (paper, Table I).
    ``roc_auc_score`` counts a tied pair as one half.  Bags of different cells are never compared, so differences
    in level between people, and between the recording conditions or tasks of a person, do not enter the score.
    A Jin cell pools the sessions of a unit, so a difference in level between its sessions does enter.
    """
    m = np.ones(len(logit), bool) if m is None else m
    cells = {}
    for c in np.unique(ds['cell'][m]):
        k = m & (ds['cell'] == c)                    # the bags of this cell (inside the subset m)
        y = ds['y'][k]
        if (y == 1).sum() >= MIN_PER_CLASS and (y == 0).sum() >= MIN_PER_CLASS:
            cells[c] = roc_auc_score(y, logit[k])    # AUC_c of Eq. 11
    cell = pd.Series(cells, dtype=float)
    # the unit is the part of the cell name before '/': inner mean of Eq. 11 (over the cells C_u of a person)
    unit = cell.groupby(cell.index.str.split('/').str[0]).mean()
    # outer mean of Eq. 11 (over the people U)
    return float(unit.mean()) if len(unit) else float('nan'), unit, cell


def calibration(logit, y, steps=100):
    """Reliability gap and logistic recalibration of a vector of logits.

    Parameters
    ----------
    logit : ndarray, (bags,)
        Bag logits.
    y : ndarray, (bags,)
        Labels 0/1.
    steps : int
        Largest number of Newton steps of the recalibration fit.

    Returns
    -------
    gap : float
        Reliability gap: the bags are put into ten bins of equal width by their predicted probability; the gap is
        the sum over the bins of the absolute difference between the mean predicted probability and the share of
        label 1, each multiplied by the share of the bags that fall into the bin.
    slope, intercept : float
        Coefficients of the logistic regression ``P(y = 1) = sigmoid(intercept + slope * logit)`` fitted to these
        bags without a penalty.  A slope of 1 with intercept 0 means that the logits need no correction; a slope
        near 0 means that the share of label 1 does not rise with the logit.  Both are NaN for a constant logit.

    Notes
    -----
    The fit is iterated by Newton's method until no coefficient changes by 1e-12 or more, for at most ``steps``
    iterations (protocol J8: "the converged logistic calibration slope and intercept"); it is not a regularised
    library routine.  It describes the saved logits; no score of the study is recalibrated with it.
    """
    p = expit(np.clip(logit, -30, 30))               # predicted probability of label 1, logits clipped to +-30
    bins = np.clip((p * 10).astype(int), 0, 9)       # bin index 0..9: [0, 0.1), [0.1, 0.2), ..., [0.9, 1]
    gap = float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins)))
    if np.std(logit) <= 1e-9:                        # a constant logit has no slope
        return gap, np.nan, np.nan
    A = np.column_stack([np.ones_like(logit), logit])                 # design matrix (bags, 2): intercept, logit
    beta = np.zeros(2)                               # (intercept, slope), started at zero
    for _ in range(steps):
        q = expit(A @ beta)                          # fitted probabilities, (bags,)
        # Newton step: (A' diag(q(1-q)) A)^-1 A'(y - q); the tiny ridge (1e-12 on the diagonal) guards against an
        # exactly singular 2 x 2 matrix
        step = np.linalg.solve((A * (q * (1 - q))[:, None]).T @ A + 1e-12 * np.eye(2), A.T @ (y - q))
        beta += step
        if np.abs(step).max() < 1e-12:               # converged
            break
    return gap, float(beta[1]), float(beta[0])


def probe_losses(logit, y):
    """Per-bag negative log-likelihood (in nats) and per-bag squared error of the predicted probability.

    Parameters
    ----------
    logit : ndarray, (bags,)
    y : ndarray, (bags,)
        Labels 0/1.

    Returns
    -------
    nll : ndarray, (bags,)
        ``-log p`` for label 1 and ``-log(1 - p)`` for label 0, with ``p = sigmoid(logit)``.  ``logaddexp`` is the
        numerically stable form: ``log(1 + exp(-z))`` and ``log(1 + exp(z))``.
    squared_error : ndarray, (bags,)
        ``(p - y)**2``; its mean is the Brier score.
    """
    z = np.clip(logit, -30, 30)                      # limits one bag's NLL to about 30 nats
    return np.where(y == 1, np.logaddexp(0, -z), np.logaddexp(0, z)), (expit(z) - y) ** 2


def all_scores(logit, ds, dataset):
    """All scores of one vector of bag logits (one model and one seed).

    Parameters
    ----------
    logit : ndarray, (bags,)
        Assessment logits of all bags of the dataset, gathered over the six folds.
    ds : dict
        Bag table (see ``load``).
    dataset : {'jin', 'mmn'}

    Returns
    -------
    out : dict
        ``usual`` (Eq. 11), ``units_in_usual``, ``cells_in_usual`` (how many people and cells were scored),
        ``nll`` and ``brier`` (means over ALL bags, also those of cells that are not scored),
        ``reliability_gap``, ``calibration_slope``, ``calibration_intercept``, and ``usual_<task>`` for every
        task or recording condition.  For Jin also ``W``, ``X``, ``T`` and ``usual_session<k>``.
    unit : pandas.Series
        Usual AUROC per person, for the seed averaging in ``main``.
    """
    sc, unit, cell = usual(logit, ds)
    nll, sq = probe_losses(logit, ds['y'])
    gap, slope, icpt = calibration(logit, ds['y'])
    out = dict(usual=sc, units_in_usual=int(len(unit)), cells_in_usual=int(len(cell)), nll=float(nll.mean()),
               brier=float(sq.mean()),
               reliability_gap=gap, calibration_slope=slope, calibration_intercept=icpt)
    # usual AUROC of one task or recording condition: the scored cells whose name ends in '/<task>', one per
    # person, averaged over people (auditory: as, ac, ascr; Jin: sart, vs)
    for t in np.unique(ds['task']):
        out[f'usual_{t}'] = float(cell[cell.index.str.endswith('/' + t)].groupby(lambda c: c.split('/')[0]).mean().mean())
    if dataset == 'jin':
        sys.path.insert(0, str(V5.parent / 'revision_v3' / 'src'))
        # the mirror-balanced scores of the v3 stage of this project, code unchanged
        import scoring as S
        # W: pairs inside one block; X: pairs at one position across two blocks; T = (445 W + 355 X) / 800
        # (S.A_W = 445 / 800; paper, end of Sec. III).  Computed per seed here; the seeds are averaged in main().
        w, x = S.balanced(logit, ds, 'W'), S.balanced(logit, ds, 'X')
        out.update(W=w, X=x, T=S.A_W * w + (1 - S.A_W) * x)
        # usual AUROC restricted to the probes of one session (cells are then unit x task inside that session)
        for sess in np.unique(ds['session']):
            out[f'usual_session{sess}'] = usual(logit, ds, ds['session'] == sess)[0]
    return out, unit


def read_runs(dataset, cfg, ds, splits):
    """Gather the assessment logits of every condition and seed, and of every control.

    In each fold a fit predicts the bags of the people of its assessment part.  The six assessment parts are
    disjoint and together hold all people, so the six fits of one condition and seed give exactly one logit for
    every bag of the dataset.

    Parameters
    ----------
    dataset : {'jin', 'mmn'}
    cfg : dict
        Run matrix (``conditions``, ``seeds``).
    ds : dict
        Bag table; ``item`` identifies a bag.
    splits : list of dict
        The six folds.

    Returns
    -------
    logits : dict
        ``{model: {seed: ndarray (bags,)}}`` in the order of ``ds``.  A control is stored as
        ``'control:<name>'`` with the single key 0, because a control has no seeds.
    fits : pandas.DataFrame
        One row per completed fit: the content of its ``complete.json``.
    missing : pandas.DataFrame
        The fits without ``complete.json`` (condition, split, seed).

    Notes
    -----
    The assertions check that a prediction file agrees with this bag table and this fold: every item is known,
    its label and unit agree with the bag table, the units lie inside the fold's assessment part, no bag is
    assessed twice, and at the end no bag is left without a prediction.  A seed with a missing fold is left out as
    a whole; it is never scored on a part of the bags.
    """
    where = pd.Series(np.arange(len(ds['item'])), index=ds['item'])      # bag identifier -> row of the bag table
    logits, fits, missing = {}, [], []
    runs = V5 / 'runs' / dataset
    for cond in cfg['conditions']:
        for seed in cfg['seeds']:
            vec, ok = np.full(len(ds['item']), np.nan), True             # NaN marks "not yet predicted"
            for s in splits:
                d = runs / cond / f"{s['split']}_seed{seed}"
                if not (d / 'complete.json').exists():                   # complete.json is written last by a fit
                    ok = False
                    missing.append(dict(condition=cond, split=s['split'], seed=seed))
                    continue
                rec = json.loads((d / 'complete.json').read_text())
                # a diagnostic fit (overridden number of epochs or a subset of the training bags; train_v5.py)
                # is not a result of the study
                assert not rec.get('diagnostic_only'), d
                fits.append(rec)
                # round_trip: read every logit back as exactly the float that was written
                p = pd.read_csv(d / 'predictions.csv', float_precision='round_trip')
                # the file also holds the training and validation bags; only the assessment bags are scored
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
    # the controls: one file per control with a logit for every bag (each from the fold that assesses its person)
    for d in sorted((runs / 'controls').glob('*/predictions.csv')):
        p = pd.read_csv(d, float_precision='round_trip').set_index('item').reindex(ds['item'])
        assert np.array_equal(p.label.to_numpy(), ds['y']) and np.isfinite(p.logit).all()
        logits[f'control:{d.parent.name}'] = {0: p.logit.to_numpy()}
    return logits, pd.DataFrame(fits), pd.DataFrame(missing)


def histories(dataset, cfg, splits):
    """Stack the per-epoch training histories of all fits of a dataset.

    Parameters
    ----------
    dataset : {'jin', 'mmn'}
    cfg : dict
        Run matrix (``conditions``, ``seeds``).
    splits : list of dict
        The six folds (``split`` gives the fold name).

    Returns
    -------
    pandas.DataFrame
        The rows of every ``history.csv`` (one row per epoch: training loss, validation NLL and usual AUROC, the
        selection criterion of Eq. 10, the head phase rates of condition A, ...), with the columns ``condition``,
        ``split`` and ``seed`` put in front.  Empty if no history exists.
    """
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
    """Percentile interval of a mean over people, from resamples of people.

    Parameters
    ----------
    values : array-like, (people,)
        One value per person: a seed-mean AUROC, or a paired difference of two seed-mean AUROCs.
    rng : numpy.random.Generator
    n : int
        Number of resamples (10,000).

    Returns
    -------
    lo, hi : float
        The 2.5 % and 97.5 % quantiles of the resampled means.

    Notes
    -----
    Whole people are drawn with replacement; the predictions stay fixed and nothing is refitted.  The interval
    therefore describes the variation between the assessed people, conditional on the fitted models.  It is
    descriptive, not a test, and no p-value is derived from it.
    """
    v = np.asarray(values, float)
    # (n, people) indices drawn with replacement -> the mean of each resample, (n,)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def bootstrap_ratio(num, den, rng, n=N_BOOT):
    """Percentile interval of a ratio of sums over people, from resamples of people.

    Used for the NLL and Brier contrasts.  Their estimate is a mean over bags, and people have different numbers
    of bags, so a resample must carry each drawn person's sum AND count.

    Parameters
    ----------
    num : array-like, (people,)
        Per person: the sum over the person's bags of the per-bag loss difference.
    den : array-like, (people,)
        Per person: the number of bags.
    rng : numpy.random.Generator
    n : int
        Number of resamples (10,000).

    Returns
    -------
    lo, hi : float
        The 2.5 % and 97.5 % quantiles of ``sum(num) / sum(den)`` over the resamples.  Descriptive, not a test.
    """
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng.integers(0, len(num), (n, len(num)))   # the same drawn people for numerator and denominator
    r = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def main(dataset):
    """Score one dataset and write the tables and the report (see the module docstring for the files).

    Parameters
    ----------
    dataset : {'jin', 'mmn'}
    """
    out = V5 / 'results'
    out.mkdir(exist_ok=True)
    cfg, ds, splits = load(dataset)
    lines = []

    def say(s=''):
        """Print a line and keep it for ``results/<dataset>_report.txt``."""
        print(s, flush=True)
        lines.append(s)

    logits, fits, missing = read_runs(dataset, cfg, ds, splits)
    need = len(cfg['seeds']) * len(splits)           # fits per condition: 3 seeds x 6 folds = 18
    say(f'== {dataset}: {len(ds["y"])} bags ({int(ds["y"].sum())} label 1), {len(set(ds["unit"]))} units; fits complete {len(fits)} of {need * len(cfg["conditions"])} ==')
    if len(missing):
        say('missing fits:\n' + missing.to_string(index=False))
    # The ledger has one line per attempt of a fit.  A failed fit was to be recorded and tried once more without
    # change (failure rule of the run matrices); failed attempts are therefore reported, whatever came after.
    ledger = [json.loads(l) for l in (V5 / 'runs' / dataset / 'ledger.jsonl').read_text().splitlines()] if (V5 / 'runs' / dataset / 'ledger.jsonl').exists() else []
    failed = [e for e in ledger if e.get('status') == 'FAILED']
    say(f'failed attempts recorded in the ledger: {len(failed)}' + ''.join(f"\n   {e['condition']} {e['split']} seed {e['seed']} attempt {e['attempt']}: {e['error']}" for e in failed))

    # ------------------------------------------------------------------------------- training diagnostics
    # Per condition, over its 18 fits, from the fits' complete.json (written by train_v5.py):
    #   selected_epoch                      the kept epoch (Eq. 10): median, smallest, largest
    #   train_usual_auroc_at_selected       usual AUROC of the kept state on the fit's own training people
    #   train_usual_auroc_last              the same after the last epoch (epoch 40)
    #   validation_usual_auroc_at_selected  usual AUROC on the validation people at the kept epoch
    #   train_loss_at_selected, _last       training loss of the kept and of the last epoch
    #   seconds                             duration of the 40 epochs of a fit (training and the validation pass
    #                                       after each epoch) -> minutes per fit and total hours
    #   peak_gpu_memory_mb                  largest value over the fits
    #   replay_max_abs_difference           largest difference between the saved assessment logits and those of
    #                                       the reloaded checkpoint (checks that the saved state is the scored one)
    # The table is descriptive.  The training-fit values were never used for selection (train_v5.py); the kept
    # epoch itself was chosen by train_v5.py from the validation AUROC (Eq. 10).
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

    # --------------------------------------------------------------------------------------------- scores
    # rows      one dict per model and seed (all scores)          -> <dataset>_scores_by_seed.csv
    # per_unit  one dict per model, seed and person (usual AUROC) -> <dataset>_per_unit.csv
    # long      one table per model and seed with a logit per bag -> <dataset>_per_item_predictions.csv
    rows, per_unit, long = [], [], []
    units = {}                                       # model -> Series (people,): seed-mean usual AUROC per person
    for model, by in logits.items():
        ss = []
        for seed, vec in by.items():
            sc, unit = all_scores(vec, ds, dataset)
            ss.append(sc)
            rows.append(dict(model=model, seed=seed, **sc))
            per_unit += [dict(model=model, seed=seed, unit=u, usual=v) for u, v in unit.items()]
            long.append(pd.DataFrame(dict(item=ds['item'], unit=ds['unit'], task=ds['task'], label=ds['y'].astype(int), model=model, seed=seed, logit=vec)))
        # Sec. III: "Per-person AUROCs are averaged over seeds before any comparison."  A control has one "seed".
        # Seeds are averaged inside each unit.
        units[model] = pd.DataFrame(per_unit).query('model == @model').groupby('unit').usual.mean()
    by_seed = pd.DataFrame(rows)
    pu = pd.DataFrame(per_unit)
    summ = []
    # One generator serves the intervals of ALL single models, drawn in the row order of the summary table
    # (conditions in the order of the run matrix, then the controls by name).  Its seed [base, 99, 0] is not one
    # of the contrast generators [base, 0..4, 0..2] below (protocol Addendum 4, item 4).
    rng0 = np.random.default_rng([SEED_BASE[dataset], 99, 0])
    for model, g in by_seed.groupby('model', sort=False):
        u = units[model]                             # (people,) seed-mean AUROC of the people with a scored cell
        lo, hi = bootstrap_mean(u.to_numpy(), rng0)
        # usual_seed_mean_of_units   the AUROC of Table I: mean over people of the seed-mean AUROC
        # units_above_half           people whose seed-mean AUROC is above 0.5 (strictly), of `units` scored people
        # usual_sd_over_seeds        spread (population SD, ddof = 0) of the per-seed score over the seeds
        r = dict(model=model, seeds=len(g), usual_seed_mean_of_units=float(u.mean()), usual_ci_lo=lo, usual_ci_hi=hi, units_above_half=int((u > 0.5).sum()), units=int(len(u)),
                 usual_sd_over_seeds=float(g.usual.std(ddof=0)))
        # every other score is the mean over the seeds of its per-seed value: NLL, Brier, calibration, the scores
        # per task and session and, for Jin, W, X and T (paper, Sec. IV: "On T (seed means)")
        for k in [c for c in g.columns if c not in ('model', 'seed')]:
            r[k] = float(g[k].mean())
        summ.append(r)
    summ = pd.DataFrame(summ).set_index('model')
    say('\n== scores (usual: per-unit AUROC averaged over seeds, then over units; interval: 10,000 unit resamples, predictions held fixed) ==')
    # columns of the printed table; the CSV holds all columns
    cols = ['usual_seed_mean_of_units', 'usual_ci_lo', 'usual_ci_hi', 'units_above_half', 'units', 'usual_sd_over_seeds', 'nll', 'brier', 'reliability_gap', 'calibration_slope'] + \
           [c for c in summ.columns if c.startswith('usual_') and c not in ('usual_seed_mean_of_units', 'usual_ci_lo', 'usual_ci_hi', 'usual_sd_over_seeds')] + \
           [c for c in ('W', 'X', 'T') if c in summ.columns]
    say(summ[cols].round(3).to_string())

    # ----------------------------------------------------------------------------------- paired contrasts
    # For each predeclared pair (a, b): the per-person difference of the seed-mean AUROCs, its mean over people
    # and a percentile interval from resamples of people.  The same people enter a and b: the contrast is paired.
    # The intervals are descriptive; no p-value is computed.
    say('\n== paired contrasts (per-unit difference of seed-mean AUROC; NLL/Brier as ratios of per-unit sums; descriptive intervals, no p-values) ==')
    con = []
    for ci, (a, b, label) in enumerate(CONTRASTS):
        if a not in logits or b not in logits:       # a model without a complete seed: say so, never skip silently
            say(f'{label}: not available (missing fits)')
            continue
        common = units[a].index.intersection(units[b].index)      # the people scored for both models
        d = (units[a][common] - units[b][common]).to_numpy()      # (people,) paired differences a - b
        # generator [base, contrast index, score index]; score index 0 = usual AUROC (protocol J8, M4)
        lo, hi = bootstrap_mean(d, np.random.default_rng([SEED_BASE[dataset], ci, 0]))
        row = dict(contrast=label, a=a, b=b, usual_difference=float(d.mean()), usual_ci_lo=lo, usual_ci_hi=hi, units=len(d), units_positive=int((d > 0).sum()))
        # the same contrast for NLL (score index 1) and Brier (score index 2), over ALL bags
        for si, metric in ((1, 'nll'), (2, 'brier')):
            # per-bag loss of each model, averaged over its seeds: (seeds, bags) -> (bags,)
            la = np.mean([probe_losses(v, ds['y'])[si - 1] for v in logits[a].values()], axis=0)
            lb = np.mean([probe_losses(v, ds['y'])[si - 1] for v in logits[b].values()], axis=0)
            # per person: sum of the per-bag differences and number of bags
            per = pd.DataFrame(dict(unit=ds['unit'], d=la - lb)).groupby('unit').d.agg(['sum', 'size'])
            # the estimate is the mean difference per bag; a positive value means that a has the larger loss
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
    main(sys.argv[1])                                # the dataset: jin or mmn
