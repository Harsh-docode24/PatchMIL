"""Mirror-balanced scores W, X and T of the Jin data, and the other scores of the v3 stage of this project.

Commented edition (30 Nov 2026) of ``revision_v3/src/scoring.py``.  The executable code is identical to the as-run
file (``as_run/revision_v3/src/scoring.py``); only comments and docstrings differ (``verify_same_code.py``).

What the paper uses from this file (paper: end of Sec. III; Sec. IV, "Jin (exploratory)")
-----------------------------------------------------------------------------------------
Only ``balanced`` (with ``balanced_parts``) and the constant ``A_W``.  The scoring script of the paper,
``revision_v5_architecture/src/evaluate_v5.py``, calls them for every vector of Jin logits and forms
``T = A_W * W + (1 - A_W) * X``.  The two functions that do the counting, ``pair_counts`` and ``balance``, are
imported from ``Jin_gap_check/clock_proof.py``.  Everything else in this file (``usual_by_unit``,
``probability_scores``, ``all_scores``, the two bootstrap functions, ``audit_view``, ``steps_and_kinds``) served
the evaluation scripts of the v3 stage.  The paper's usual AUROC, NLL, Brier and calibration come from
``evaluate_v5.py``, not from here.

The mirror-balanced scores, as the paper defines them
-----------------------------------------------------
A cell is one identity unit x task.  Inside a cell, a pair is one mind-wandering probe (label 1) and one on-task
probe (label 0).  A pair is ranked correctly if the mind-wandering probe has the higher score; a tie counts one
half.

W  The two probes lie in ONE BLOCK.  The slots are the positions of the probes in the block.
X  The two probes lie at ONE POSITION in TWO BLOCKS of the cell.  The slots are the blocks.

Per cell and pair of slots (u, v) there are two orientations: the mind-wandering probe sits in u, or in v.  The
share of correctly ranked pairs is computed for each orientation and the two shares are averaged.  A slot pair
seen in one orientation only is dropped.  Slot pairs are pooled, over all cells and units, with the weights
2 n1 n2 / (n1 + n2), where n1 and n2 are the numbers of pairs in the two orientations.

T  ``T = 0.556 W + 0.444 X``: ``A_W = 445 / 800 = 0.55625``.  445 and 355 are the sums of the pair weights of W
   and X in the earlier analysis of this project (444.6 and 355.1 on the 2,424 probes of the v3 stage).  The
   weights were fixed then and are not re-derived: on the 2,416 probes of the paper the sums are 440.6 and 351.3
   (``revision_v5_architecture/results/jin_balanced_coverage.txt``; protocol Addendum 4, item 2).  T is a
   fixed-weight summary of two estimates.

What the scores cancel, and what they do not
--------------------------------------------
The mirror-balanced scores cancel only clock effects that are additive in block and position.  Under W, a term of
the score that is constant within a block drops out of every pair, and an effect of position that is the same in
every block of the cell favours one orientation and works against the other.  Under X the roles of block and
position are exchanged.  A score made only of such effects and of noise that is independent of the reports has
the expected value 0.5.  A clock effect whose position profile differs between blocks or sessions is not
cancelled (``revision_v3/EVALUATION_ASSUMPTIONS.md``, Sec. 2, with a counterexample).

The scores use only probes in slot pairs seen in both orientations: 926 of the 2,416 probes, from 26 of the 29
units.  The usual AUROC uses 2,136 probes of 27 units.  The two are different quantities on different probes.

No p-value is computed in this file.  The label-shuffle p-values of the earlier stages were withdrawn as invalid
and stay withdrawn.  The bootstrap intervals below are descriptive, not tests.  Scores are never reversed.

Input
-----
The scoring functions take ``ds``, the dictionary of the Jin loader (``revision_v3/src/data.py`` at the v3 stage,
``revision_v5_architecture/src/data_jin.py`` for the paper) with one entry per probe:

==========  ==========================================================================================
y           label: 1 mind wandering, 0 on task
cell        ``'<identity unit>/<task>'``
block       ``'<recording>/<block number>'``: one block of one recording
pos         position of the probe in its block (1, 2, ...)
samepos     ``'<identity unit>/<task>/<position>'``: all probes of a cell at one position
slot_block  integer code of a block inside its unit and task: 10 * r + b.  r = 1, 2, ... numbers the
            recordings of the unit in the order of the probe table; b = 1, 2, 3 is the rank of the
            block among the blocks of its task in that recording
task, session, identity, recording   used by the v3-stage functions only
==========  ==========================================================================================

This file is a library: it writes nothing and has no command line.  Importing it also imports
``Jin_gap_check/clock_proof.py``, which must lie next to ``revision_v3/``.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# clock_proof.py lies in Jin_gap_check/, next to revision_v3/ (parents[2] is the folder that holds both).
# Importing it runs no analysis: its main() is called only when the file is run as a script.  The import sets
# the environment variable OMP_NUM_THREADS to 1 if it is not set yet (the line after its first two imports).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'Jin_gap_check'))
import clock_proof as CP                 # noqa: E402

# Weight of W in T; the weight of X is 1 - A_W = 355 / 800 = 0.44375.  445 and 355 are the rounded sums of the
# pair weights of W and X at the v3 stage (see the module docstring).  The paper prints 0.556 and 0.444.
A_W = 445.0 / 800.0
# A cell enters the usual AUROC only with at least 4 probes of each class.
MIN_PER_CLASS = 4


def usual_by_unit(s, ds):
    """AUROC per identity unit (mean over its scorable tasks) and per cell.

    The usual AUROC of the v3 stage is the mean of the first result over units.  It is the definition of paper
    Eq. 11; for the paper it is computed by ``evaluate_v5.usual``.

    Parameters
    ----------
    s : ndarray, (probes,)
        One score per probe; a higher score means mind wandering.
    ds : dict
        Probe table with ``cell`` and ``y``.

    Returns
    -------
    unit : pandas.Series
        Mean cell AUROC of every unit that has at least one scored cell.
    cell : pandas.Series
        AUROC of every cell with at least ``MIN_PER_CLASS`` probes of each class.
    """
    cells = {}
    for c in np.unique(ds['cell']):
        m = ds['cell'] == c
        y = ds['y'][m]
        if (y == 1).sum() >= MIN_PER_CLASS and (y == 0).sum() >= MIN_PER_CLASS:
            cells[c] = roc_auc_score(y, s[m])
    cell = pd.Series(cells, dtype=float)
    unit = cell.groupby(cell.index.str.split('/').str[0]).mean()       # the unit is the cell name before '/'
    return unit, cell


def balanced_parts(s, ds, which):
    """Numerator and denominator of the mirror-balanced score per identity unit (so units can be resampled).

    Parameters
    ----------
    s : ndarray, (probes,)
        One score per probe; a higher score means mind wandering.
    ds : dict
        Probe table (see the module docstring).
    which : {'W', 'X'}
        ``'W'``: pairs inside one block, slots are positions.  Any other value selects X: pairs at one position,
        slots are blocks.

    Returns
    -------
    num : pandas.Series
        Per unit: the sum, over the usable slot pairs of its cells, of weight x mean of the two orientation
        shares.
    den : pandas.Series
        Per unit: the sum of the weights 2 n1 n2 / (n1 + n2).  It is 0 for a unit without a usable slot pair.

    Notes
    -----
    The score of any set of units is ``num.sum() / den.sum()``.  Pairs are formed inside a cell only, so two
    probes of different units or tasks are never compared.
    """
    # group: the probes among which pairs are formed.  slot: what distinguishes the two probes of a pair.
    #   W: group = one block,                       slot = position in the block
    #   X: group = one position of a unit and task, slot = block
    group, slot = (ds['block'], ds['pos']) if which == 'W' else (ds['samepos'], ds['slot_block'])
    num, den = {}, {}
    for c in np.unique(ds['cell']):
        m = ds['cell'] == c                          # the probes of this cell
        # pair_counts: wins and numbers of pairs per slot pair and orientation; balance: the weighted sums
        n_, d_, _ = CP.balance(*CP.pair_counts(s[m], ds['y'][m], group[m], slot[m]))
        u = c.split('/')[0]                          # the unit of the cell; its two tasks are added up
        num[u], den[u] = num.get(u, 0.0) + n_, den.get(u, 0.0) + d_
    return pd.Series(num), pd.Series(den)


def balanced(s, ds, which):
    """The mirror-balanced score W or X of a vector of scores, pooled over all cells and units.

    Parameters
    ----------
    s : ndarray, (probes,)
        One score per probe; a higher score means mind wandering.
    ds : dict
        Probe table (see the module docstring).
    which : {'W', 'X'}

    Returns
    -------
    float
        Sum of the numerators over the sum of the weights, see ``balanced_parts``.  The share of correctly
        ranked pairs after balancing: 0.5 is the chance level, 1 means that every usable pair is ranked correctly.
    """
    num, den = balanced_parts(s, ds, which)
    return float(num.sum() / den.sum())


def probability_scores(logit, y):
    """NLL, Brier score and calibration of a vector of logits (v3 stage; not used for the paper).

    Parameters
    ----------
    logit : ndarray, (probes,)
    y : ndarray, (probes,)
        Labels 0/1.

    Returns
    -------
    dict
        ``nll`` (mean negative log-likelihood in nats, probabilities clipped at 1e-7), ``brier``,
        ``reliability_gap`` (ten bins of equal width), ``calibration_slope`` and ``calibration_intercept`` (NaN for
        a constant logit).

    Notes
    -----
    The slope comes from scikit-learn's logistic regression with a very weak penalty (C = 1e6).  For the paper,
    ``evaluate_v5.calibration`` fits the slope by Newton's method instead.
    """
    p = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    eps = 1e-7
    nll = float(-np.mean(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))))
    brier = float(np.mean((p - y) ** 2))
    bins = np.clip((p * 10).astype(int), 0, 9)       # bin index 0..9 of the predicted probability
    # sum over the bins of |mean predicted probability - share of label 1| x share of the probes in the bin
    ece = float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in np.unique(bins)))
    if np.std(logit) > 1e-9:
        cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit[:, None], y)
        slope, intercept = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    else:                                            # a constant logit has no slope
        slope, intercept = np.nan, np.nan
    return dict(nll=nll, brier=brier, reliability_gap=ece, calibration_slope=slope, calibration_intercept=intercept)


def all_scores(logit, ds):
    """All scores of one vector of logits at the v3 stage (not used for the paper).

    Parameters
    ----------
    logit : ndarray, (probes,)
    ds : dict
        Probe table (see the module docstring).

    Returns
    -------
    out : dict
        ``usual``, ``W``, ``X``, ``T``, the numbers of units and cells in the usual score, the entries of
        ``probability_scores``, ``nll_of_constant_prior``, and the usual AUROC per task and per session.
    unit : pandas.Series
        Usual AUROC per unit.

    Notes
    -----
    Two details differ from the scoring of the paper (``evaluate_v5.py``).  The constant prior here is the pooled
    label rate of all probes in ``ds``, not a training constant per fold.  The per-session score needs only 2
    probes of each class in a cell and is a mean over cells, not over units.
    """
    unit, cell = usual_by_unit(logit, ds)
    w, x = balanced(logit, ds, 'W'), balanced(logit, ds, 'X')
    out = dict(usual=float(unit.mean()), W=w, X=x, T=A_W * w + (1 - A_W) * x, units_in_usual=int(len(unit)), cells_in_usual=int(len(cell)))
    out.update(probability_scores(logit, ds['y']))
    prior = np.full(len(logit), np.log(ds['y'].mean() / (1 - ds['y'].mean())))     # logit of the pooled label rate
    out['nll_of_constant_prior'] = probability_scores(prior, ds['y'])['nll']
    for t in np.unique(ds['task']):
        out[f'usual_{t}'] = float(np.mean([v for c, v in cell.items() if c.endswith('/' + t)]))
    for sess in np.unique(ds['session']):
        vals = []
        for c in np.unique(ds['cell']):
            m = (ds['cell'] == c) & (ds['session'] == sess)             # the probes of this cell in this session
            y = ds['y'][m]
            if (y == 1).sum() >= 2 and (y == 0).sum() >= 2:
                vals.append(roc_auc_score(y, logit[m]))
        out[f'usual_session{sess}'] = float(np.mean(vals))
    return out, unit


def bootstrap_units(values, rng, n=10000):
    """Percentile interval of the mean over identity units (predictions held fixed).

    Parameters
    ----------
    values : array-like, (units,)
        One value per unit.
    rng : numpy.random.Generator
    n : int
        Number of resamples of units.

    Returns
    -------
    lo, hi : float
        The 2.5 % and 97.5 % quantiles of the resampled means.  Descriptive, not a test.
    """
    v = np.asarray(values, float)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)           # (n,) means of the resamples
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def bootstrap_balanced_difference(parts_a, parts_b, rng, n=5000):
    """Interval for a difference of balanced scores, resampling identity units (predictions held fixed).

    v3 stage; not used for the paper, which gives no interval for W, X or T (none was predeclared).

    Parameters
    ----------
    parts_a, parts_b : tuple of pandas.Series
        ``(num, den)`` of two models from ``balanced_parts``, for the same rule.
    rng : numpy.random.Generator
    n : int
        Number of resamples of units.

    Returns
    -------
    lo, hi : float
        The 2.5 % and 97.5 % quantiles of score a minus score b.  Descriptive, not a test.

    Notes
    -----
    A balanced score is a ratio of sums over units.  Each resample therefore draws whole units and recomputes
    both ratios from the drawn units' numerators and denominators; both models use the same draw.
    """
    units = parts_a[0].index
    na, da, nb, db = (p.reindex(units).to_numpy() for p in (*parts_a, *parts_b))       # four arrays, (units,) each
    idx = rng.integers(0, len(units), (n, len(units)))                                # the drawn units, (n, units)
    d = na[idx].sum(axis=1) / da[idx].sum(axis=1) - nb[idx].sum(axis=1) / db[idx].sum(axis=1)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def audit_view(ds):
    """The v3 dataset in the layout that evaluation_audit.steps / pair_kinds expect.

    ``evaluation_audit.py`` is the evaluation audit of the v3 stage (``revision_v3/src/evaluation_audit.py`` in
    the study folder).  It names the unit ``person`` and the recording ``rec``, and it takes a mask ``use`` of the
    probes to score; here all probes are used.
    """
    n = len(ds['y'])
    return dict(use=np.ones(n, bool), cell=ds['cell'], person=ds['identity'], block=ds['block'], pos=ds['pos'],
                samepos=ds['samepos'], slot_block=ds['slot_block'], rec=ds['recording'])


def steps_and_kinds(logit, ds):
    """From the usual to the balanced score in steps, and the share of correctly ranked pairs by kind of pair.

    The computations of the v3-stage evaluation audit (its Part 1), applied to any per-probe score.  Not used for
    the paper.

    Parameters
    ----------
    logit : ndarray, (probes,)
    ds : dict
        Probe table (see the module docstring).

    Returns
    -------
    dict
        For each rule r in (W, X) the entries of ``evaluation_audit.steps`` with the prefix ``'<r>_'``: coverage
        (among them the pairs seen and usable, the cells and units that contribute, the weight sum) and the
        score in steps that separate eligibility (only slot pairs seen in both orientations), weighting and
        mirroring.  Then the share of correctly ranked pairs, and the number of pairs, for three kinds of pairs
        inside a cell: same block, other block of the same recording, other recording.

    Notes
    -----
    The assertion compares the balanced score of the audit, which is a separate implementation, with
    ``balanced`` of this file.
    """
    import evaluation_audit as EA
    D, y, out = audit_view(ds), ds['y'], {}
    for r in ('W', 'X'):
        st = EA.steps(logit, y, D, r)
        assert abs(st['balanced'] - balanced(logit, ds, r)) < 1e-9, 'two implementations of the balanced score disagree'
        out.update({f'{r}_{k}': v for k, v in st.items()})
    # (3,) each: same block, other block of the same recording, other recording
    share, cnt = EA.pair_kinds(logit, y, D)
    out.update(same_block=float(share[0]), other_block_same_session=float(share[1]), other_session=float(share[2]),
               n_same_block=int(cnt[0]), n_other_block_same_session=int(cnt[1]), n_other_session=int(cnt[2]))
    return out
