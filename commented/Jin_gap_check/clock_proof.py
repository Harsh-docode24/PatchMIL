"""Mirror-balanced scoring of the Jin probes (``pair_counts``, ``balance``) and the earlier analysis around them.

Commented edition (30 Nov 2026) of ``Jin_gap_check/clock_proof.py``.  The executable code is identical to the
as-run file (``as_run/Jin_gap_check/clock_proof.py``); only comments and docstrings differ
(``verify_same_code.py``).

What the paper uses from this file
----------------------------------
Only two functions: ``pair_counts()`` and ``balance()``.  They are the counting core of the mirror-balanced scores
W, X and T = 0.556 W + 0.444 X of the Jin data (paper: definition at the end of Sec. III, values of T in Sec. IV).
``revision_v3/src/scoring.py`` imports this file and applies the two functions to every cell;
``revision_v5_architecture/src/evaluate_v5.py`` calls ``scoring.py`` for every vector of Jin logits.

Everything else in this file (``mirror_auc`` and all functions after it, including ``main``) is the analysis of
the v2 stage of this project for which the two functions were first written.  It is not used by the paper.  It is
kept unchanged because the file is imported as it ran.

The scores, as the paper defines them
-------------------------------------
A cell is one identity unit x task.  A pair is one mind-wandering probe and one on-task probe of the same cell.
A pair is ranked correctly if the mind-wandering probe has the higher score; a tie counts one half.

W  ranks the two probes within ONE BLOCK.  Slots are the positions of the probes in the block.
X  ranks the two probes at ONE POSITION across TWO BLOCKS.  Slots are the blocks.

Per cell and pair of slots (u, v), the pairs come in two orientations: the mind-wandering probe sits in u, or it
sits in v.  The share of correctly ranked pairs is computed for each orientation, and the two shares are averaged.
Slot pairs are pooled with the weights 2 n1 n2 / (n1 + n2), where n1 and n2 are the numbers of pairs in the two
orientations.  A slot pair seen in one orientation only has no mirror image and is dropped.  The sums of these
weights in the earlier analysis of this project (445 for W, 355 for X) give the weights of T
(``scoring.A_W = 445 / 800``).  The networks' T in the paper is the mean over the three seeds.

How the two functions divide the work
-------------------------------------
``pair_counts(score, y, group, slot)``  forms all pairs inside each ``group`` and counts, per pair of slots and
orientation, the pairs and the correctly ranked pairs.  W: ``group`` = block, ``slot`` = position.  X: ``group`` =
all probes of the cell at one position, ``slot`` = block.

``balance(wins, cnt)``  averages the two orientations of every slot pair and returns the weighted sum, the sum of
the weights and the number of pairs used.

The caller passes the probes of ONE cell, adds numerators and denominators over the cells, and divides at the end.

What the scores cancel, and what they do not
--------------------------------------------
The mirror-balanced scores cancel only clock effects that are additive in block and position.  Under W both
probes of a pair share the block, so a term of the score that is constant within a block drops out; an effect of
position that is the same in every block of the cell favours one orientation and works against the other.  For a
score that carries nothing else but noise that is independent of the reports, the average of the two shares is
0.5 in expectation.  Under X the roles of block and position are exchanged.

The v2-stage plan in this file claimed more: that ANY score that is a function of time plus noise gets 0.5 (hence
the file name and the earlier title, "two scoring rules that no clock can pass").  The evaluation audit of the v3
stage showed that this is not so (``revision_v3/EVALUATION_ASSUMPTIONS.md``, Sec. 2): a clock effect whose
position profile differs between blocks or sessions is not cancelled, and neither is continuous time inside a
slot.  Since then the scores are called mirror-balanced, not "clock-proof".  The file keeps its name.

The earlier analysis in this file (v2 stage; not used by the paper)
-------------------------------------------------------------------
Its starting point: ``time_matched.py`` compared probes at the same position in a block, but a model given only
the clock still scored 0.551 there, because block and session also carry time.  The plan below is kept from the
as-run file, which states that it was fixed before any of these results were seen and that the rules were
developed on synthetic data only (``synthetic_check.py``).

Rules      W (same block) was the primary rule, for BASE (EEG band power); X (same position) the complementary
           one.  W leaves out information that lies between blocks, X information that lies inside a block.
           Balancing is done inside each person and task, because a clock may act differently in the two tasks.
Secondary  the plain mean over persons with at least 20 usable pairs; BASE+BEHAV minus BEHAV.
Models     BASE, BEHAV, TIME, NO-EEG and BASE+BEHAV exactly as in ``time_matched.py``, plus
           GBM          a non-linear model on the BASE features (gradient boosting: 200 trees of at most 8
                        leaves, learning rate 0.05, L2 1.0, balanced classes; fixed, not tuned);
           CLOCK-POS    the share of mind-wandering reports at that task and position among the OTHER people;
           CLOCK-BLOCK  the same share by task, session and block.
           Within a cell, CLOCK-POS depends on the position alone and CLOCK-BLOCK on the block alone.  Both
           must score exactly 0.5 under W and X: a check of the construction.
Chance     label shuffles, every model refitted each time: labels shuffled inside each block, and labels
           shuffled among the probes at the same position in a block, inside person x task.  ``main`` turns them
           into p-values.  THESE P-VALUES WERE WITHDRAWN AS INVALID at the v3 stage: the shuffles assume that
           reports can be exchanged across positions or across blocks, which fails when report rates vary with
           position or with block, and no shuffle test passed the calibration check of that stage
           (``revision_v3/EVALUATION_ASSUMPTIONS.md``, Sec. 4).  They stay withdrawn, they are not results, and
           the paper computes no p-value.
Checks     (1) simulation on the real probe layout: reports that depend only on the clock, scores that are
               nothing but a noisy clock;
           (2) sensitivity: noise scores with an injected effect of known size.

Inputs and outputs of ``main`` (not needed for the paper)
---------------------------------------------------------
``main`` needs ``analyze.py``, ``raise_signal.py`` and ``time_matched.py`` of ``Jin_gap_check/`` with the feature
cache and the behaviour logs they read.  It writes ``results/clock_proof.csv`` (with the withdrawn p-values in
the columns ``p_within_block`` and ``p_same_position``), ``clock_proof_per_person.csv``, the two tables of
shuffle scores ``clock_proof_null_*.csv``, ``clock_proof_power.csv``, ``clock_proof_simulation.csv``,
``descriptive_by_position.csv``, ``descriptive_by_block.csv`` and ``clock_proof_summary.txt``.

Run (the earlier analysis only; it refits all models for every label shuffle)::

    python clock_proof.py          (add --dry to run the whole pipeline on shuffled labels; nothing is saved)

``pair_counts`` and ``balance`` themselves use only numpy and read or write no file.  Importing this file also
imports pandas, joblib, scipy and scikit-learn (the import lines below), which the earlier analysis needs.
"""
import os
import sys

# Sets the environment variable OMP_NUM_THREADS to 1 unless it is already set.  The line stands before the numpy
# import below.  main() runs the label shuffles in parallel worker processes (joblib).
os.environ.setdefault('OMP_NUM_THREADS', '1')

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent               # Jin_gap_check/
RES = HERE / 'results'
# The constants below belong to the earlier analysis (main); pair_counts and balance do not use them.
N_PERM = 400                                         # label shuffles of each kind
SEED = 20261121                                      # seed of the shuffles and of the simulations
MODELS = ['BASE', 'GBM', 'BEHAV', 'BASE+BEHAV', 'TIME', 'CLOCK-POS', 'CLOCK-BLOCK', 'NO-EEG']
KINDS = ['usual', 'W', 'X', 'W_person_mean', 'X_person_mean']
DIFF = 'BASE+BEHAV minus BEHAV'
MIN_PAIRS = 20                                       # a person enters the per-person mean with >= 20 usable pairs


def pair_counts(score, y, group, slot):
    """Count pairs and correctly ranked pairs of one cell, per pair of slots and orientation.

    Used by the paper (through ``revision_v3/src/scoring.py``) for the mirror-balanced scores W and X.

    A pair is one mind-wandering probe (``y == 1``) and one on-task probe (``y == 0``) with the same value of
    ``group``.  It is ranked correctly if the mind-wandering probe has the higher score; a tie counts one half.
    Each pair is filed under the two slots that its probes occupy and under its orientation, that is which of
    the two slots holds the mind-wandering probe.

    Parameters
    ----------
    score : ndarray, (n,)
        Scores of the probes of ONE cell (identity unit x task); the caller makes that selection.  A higher score
        means mind wandering.  The scores are used as they are and are never reversed.
    y : ndarray, (n,)
        Labels: 1 mind wandering, 0 on task.  Probes with any other value form no pair.
    group : ndarray, (n,)
        Pairs are formed only between probes with the same group value.
        W: the block of the probe.  X: the position of the probe within its unit and task.
    slot : ndarray of int, (n,)
        The slot of each probe, an integer from 1 to 999.
        W: the position of the probe in its block.  X: an integer code of the block.

    Returns
    -------
    wins : dict
        ``{key: float}``: the sum of the pair outcomes (1 correct, 0.5 tie, 0 wrong) of the pairs filed under
        ``key``.
    cnt : dict
        ``{key: int}``: the number of these pairs.

    Notes
    -----
    Key.  For slots a (mind-wandering probe) and b (on-task probe) the key is
    ``sign(a - b) * (1000 * min(a, b) + max(a, b))``.  Its absolute value names the unordered pair of slots; this
    is unique because slots are below 1000.  Its sign is the orientation: positive if the mind-wandering probe
    holds the slot with the larger number (under W the later position in the block), negative if it holds the
    slot with the smaller number.  ``balance`` pairs the keys ``+l`` and ``-l``.

    Same slot.  A pair whose two probes share the slot has the key 0 and is skipped: it has no second orientation
    to be mirrored with.

    Pooling inside the cell.  The counts are added over all groups.  Under W, for example, the pairs at the
    positions (2, 5) of all blocks of the cell are counted together, separately for "mind wandering at 5" and
    "mind wandering at 2".
    """
    wins, cnt = {}, {}
    for g in np.unique(group):
        m = group == g                               # the probes of this group (W: one block; X: one position)
        # indices of its mind-wandering probes (n1 of them) and of its on-task probes (n0)
        i1, i0 = np.flatnonzero(m & (y == 1)), np.flatnonzero(m & (y == 0))
        if len(i1) == 0 or len(i0) == 0:             # a pair needs one probe of each kind
            continue
        d = score[i1][:, None] - score[i0][None, :]  # (n1, n0): mind-wandering score minus on-task score
        w = (d > 0) + 0.5 * (d == 0)                 # (n1, n0) pair outcome: 1 correct, 0.5 tie, 0 wrong
        a, b = slot[i1][:, None], slot[i0][None, :]  # slots of the two probes: (n1, 1) and (1, n0)
        # (n1, n0) signed key: slot pair in the absolute value, orientation in the sign (see Notes)
        key = np.sign(a - b) * (np.minimum(a, b) * 1000 + np.maximum(a, b))
        for l in np.unique(key):
            if l == 0:                               # both probes in the same slot: nothing to mirror
                continue
            s = key == l                             # the pairs of this slot pair and orientation
            wins[int(l)] = wins.get(int(l), 0.0) + float(w[s].sum())
            cnt[int(l)] = cnt.get(int(l), 0) + int(s.sum())
    return wins, cnt


def balance(wins, cnt):
    """Average the two orientations of every slot pair and pool the slot pairs with their weights.

    Used by the paper (through ``revision_v3/src/scoring.py``) for the mirror-balanced scores W and X.

    Parameters
    ----------
    wins, cnt : dict
        The output of ``pair_counts`` for one cell.

    Returns
    -------
    num : float
        Sum over the usable slot pairs of ``w * 0.5 * (share_plus + share_minus)``, where ``share_plus`` and
        ``share_minus`` are the shares of correctly ranked pairs in the two orientations and ``w`` is the weight
        of the slot pair.
    den : float
        Sum of the weights ``w``.  The mirror-balanced score of the cell is ``num / den``; callers add ``num`` and
        ``den`` over cells first, so that slot pairs of all cells are pooled with the same weights.
    used : int
        Number of pairs in the usable slot pairs (both orientations together).

    Notes
    -----
    Usable.  A slot pair is used only if it has pairs in BOTH orientations.  With one orientation there is
    nothing to average, and the slot pair is dropped.

    Mirroring.  The two shares are averaged with equal weight, however many pairs each orientation has.  Suppose
    the score contains a term g that depends on the slot alone.  In one orientation this term enters the score
    difference of a pair as g(v) - g(u), in the other as g(u) - g(v): it favours one orientation and works against
    the other.  A score that is nothing but such a term gets exactly 0.5 (one share is 1 and the other 0, or both
    are 0.5).  This is the sense in which the scores cancel clock effects that are additive in block and
    position, and only those.

    Weight.  ``w = 2 a b / (a + b)`` is the harmonic mean of the two numbers of pairs a and b.  It is small when
    one orientation is rare: 10 and 1 pairs weigh 1.8, 5 and 5 pairs weigh 5.  The weights are not numbers of
    independent observations, because one probe enters many pairs.
    """
    num = den = 0.0
    used = 0
    for l in {abs(k) for k in cnt}:                  # every unordered pair of slots that occurs
        a, b = cnt.get(l, 0), cnt.get(-l, 0)         # pairs with mind wandering in the larger / the smaller slot
        if a and b:                                  # usable only if both orientations occur
            w = 2.0 * a * b / (a + b)                # weight of the slot pair (n1 = a, n2 = b in the paper)
            num += w * 0.5 * (wins[l] / a + wins[-l] / b)      # mean of the two shares of correctly ranked pairs
            den += w
            used += a + b
    return num, den, used


# ------------------------------------------------------------------------------------------------------------
# Everything below is the earlier analysis (v2 stage of this project).  It is not used by the paper.
# ------------------------------------------------------------------------------------------------------------
def mirror_auc(score, y, person, cell, group, slot, use):
    """Mirror-balanced AUROC, balanced inside each cell (person x task).

    Parameters
    ----------
    score, y : ndarray, (n,)
        Score and label (1 mind wandering, 0 on task) of every probe.
    person, cell : ndarray, (n,)
        Person and cell (``'<person>/<task>'``) of every probe.
    group, slot : ndarray, (n,)
        As in ``pair_counts``.
    use : bool ndarray, (n,)
        The probes that are scored.

    Returns
    -------
    value : float
        Sum of the numerators over the sum of the weights, over all cells (NaN if there is no usable slot pair).
    per : pandas.Series
        The same ratio per person, for the persons with at least ``MIN_PAIRS`` usable pairs.
    seen : int
        Number of pairs that occupy two different slots.
    used : int
        Number of these pairs in usable slot pairs.
    tot : float
        Sum of the weights.  The output of ``main`` calls it "effective balanced pairs"; the weights are not
        numbers of independent observations.
    """
    num, den, used, seen = {}, {}, {}, 0
    for c in np.unique(cell[use]):
        m = use & (cell == c)
        p = person[m][0]                             # the person of this cell
        wins, cnt = pair_counts(score[m], y[m], group[m], slot[m])
        n_, d_, u_ = balance(wins, cnt)
        num[p], den[p], used[p] = num.get(p, 0.0) + n_, den.get(p, 0.0) + d_, used.get(p, 0) + u_
        seen += sum(cnt.values())
    per = pd.Series({p: num[p] / den[p] for p in num if used[p] >= MIN_PAIRS}, dtype=float)
    tot = sum(den.values())
    return (sum(num.values()) / tot if tot else np.nan), per, seen, sum(used.values()), tot


def clock_share(y, person, use, keys):
    """Share of mind-wandering reports among the OTHER people's probes with the same key.

    The score of a probe is a function of its key alone (CLOCK-POS: task and position; CLOCK-BLOCK: task, session
    and block), computed without the probe's own person.  A key with fewer than 20 probes of the other people
    gets their overall share instead.
    """
    s = np.full(len(y), np.nan)
    for p in np.unique(person[use]):
        tr, te = use & (person != p), use & (person == p)      # all other persons / this person
        table = pd.Series(y[tr]).groupby(keys[tr]).agg(['mean', 'size'])
        ok = table['size'] >= 20
        s[te] = pd.Series(keys[te]).map(table['mean'][ok]).fillna(y[tr].mean()).to_numpy()
    return s


def gbm_scores(X, y, person, use):
    """Leave-one-person-out scores of a gradient-boosting classifier on the features ``X`` (model GBM).

    The settings are those of the plan (200 trees of at most 8 leaves, learning rate 0.05, L2 1.0, balanced
    classes, no early stopping); nothing is tuned.  Returns one decision value per probe, NaN outside ``use``.
    """
    s = np.full(len(y), np.nan)
    for p in np.unique(person[use]):
        tr, te = use & (person != p), use & (person == p)
        clf = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=8, learning_rate=0.05, l2_regularization=1.0,
                                             class_weight='balanced', early_stopping=False, random_state=0)
        s[te] = clf.fit(X[tr], y[tr]).decision_function(X[te])
    return s


def all_scores(D, y):
    """Scores of the eight models for the labels ``y``: a dict ``{model: ndarray (n,)}``.

    Every score of a person comes from a model fitted on the probes and labels of the other persons.  ``y`` is an
    argument because ``one_shuffle`` passes shuffled labels.
    """
    import time_matched as T
    # BASE, BEHAV, TIME, NO-EEG, BASE+BEHAV: leave-one-person-out logistic regressions and their fusions
    sc = T.all_scores(D['Z'], D['C'], y, D['person'], D['task'], D['use'])
    sc['GBM'] = gbm_scores(D['Z']['BASE'], y, D['person'], D['use'])
    sc['CLOCK-POS'] = clock_share(y, D['person'], D['use'], D['key_pos'])
    sc['CLOCK-BLOCK'] = clock_share(y, D['person'], D['use'], D['key_block'])
    return sc


def rules(score, y, D):
    """Both rules for one score: the outputs of ``mirror_auc`` for rule W and for rule X."""
    return (mirror_auc(score, y, D['person'], D['cell'], D['block'], D['pos'], D['use']),            # rule W
            mirror_auc(score, y, D['person'], D['cell'], D['samepos'], D['slot_block'], D['use']))   # rule X


def stats(sc, y, D):
    """All summary values of one set of scores: a dict ``{(model, kind): float}``.

    For every model: the usual score (``analyze.person_auc``, mean over persons), W and X pooled over all cells,
    and the plain means of W and X over persons.  For every kind also the difference BASE+BEHAV minus BEHAV.
    """
    import analyze as A
    out = {}
    for k in MODELS:
        w, x = rules(sc[k], y, D)
        out[(k, 'usual')] = float(A.person_auc(sc[k], y, D['person'], D['task'], D['use']).mean())
        out[(k, 'W')], out[(k, 'W_person_mean')] = float(w[0]), float(w[1].mean())
        out[(k, 'X')], out[(k, 'X_person_mean')] = float(x[0]), float(x[1].mean())
    for kind in KINDS:
        out[(DIFF, kind)] = out[('BASE+BEHAV', kind)] - out[('BEHAV', kind)]
    return out


def one_shuffle(seed, groups, D):
    """One label shuffle: shuffle the labels inside ``groups``, refit every model, recompute all summary values.

    The distributions built from these shuffles gave the p-values of the earlier analysis, which were withdrawn
    as invalid (see the module docstring).
    """
    import time_matched as T
    yp = T.shuffle_within(D['y'], groups, D['use'], np.random.default_rng(seed))
    return stats(all_scores(D, yp), yp, D)


def main():
    """Run the earlier analysis (v2 stage) and write its tables into ``results/``.  Not used by the paper.

    Steps: build the probe table and the slots; score the eight models; 400 label shuffles of each of two kinds
    with refits; two checks (clock-only simulation, sensitivity); descriptive tables by position and by block.
    The p-values that this function prints and saves were withdrawn as invalid and are not results.
    """
    import analyze as A
    import raise_signal as R
    import time_matched as T
    dry = '--dry' in sys.argv
    n_perm = 24 if dry else N_PERM
    rng = np.random.default_rng(SEED)
    meta, f, eye = R.load()                          # probe table and feature matrices of the v2 stage
    bt = R.behaviour_and_time(meta)                  # behaviour summaries and clock variables per probe
    assert (bt.recording.values == meta.recording.values).all() and (bt.probe.values == meta.probe.values).all()
    n = len(meta)
    y, person, task, group = meta.label.to_numpy(), meta.person.to_numpy(), meta.task.to_numpy(), meta.group.to_numpy()
    # valid: features extracted and at least 31.5 s of task EEG before the probe; use: valid and labelled
    valid = meta.ok.to_numpy(bool) & (meta['hist'].to_numpy() >= A.MIN_HIST_MAIN)
    use = valid & np.isfinite(y)
    # raw feature matrices of the three fitted families: EEG band power (45), behaviour (5), clock (4)
    raw = {'BASE': f['base'],
           'BEHAV': bt[['mean_rt', 'sd_rt', 'err_rate', 'last_rt', 'last_err']].to_numpy(float),
           'TIME': np.column_stack([meta['t0'].to_numpy(), bt.since_block_start, bt.probe_in_block, bt.block_no]).astype(float)}
    pos = bt.probe_in_block.to_numpy().astype(int)   # position of the probe in its block: the slot of rule W
    # rank of the block among the blocks of its task in the recording (1, 2, ...)
    rank = meta.assign(b=bt.block_no.to_numpy()).groupby(['recording', 'task']).b.rank(method='dense').to_numpy().astype(int)
    # number of the recording among the recordings of its person (0, 1, ...)
    recno = meta.groupby('person').recording.transform(lambda s: pd.factorize(s)[0]).to_numpy().astype(int)
    session = meta.session.to_numpy().astype(int)
    # pair_counts needs integer slots from 1 to 999; rank <= 9 keeps the block code below unique
    assert pos.min() >= 1 and pos.max() < 1000 and rank.min() >= 1 and rank.max() <= 9
    ptask = np.char.add(np.char.add(person.astype(str), '/'), task.astype(str))      # cell: 'person/task'
    # D: everything the scoring functions need, one entry per probe
    #   slot_block  (recno + 1) * 10 + rank: integer code of the block, the slot of rule X
    #   Z, C        z-scored features (inside recording x task, no labels) and C = 45 / number of features
    #   block       'recording/block number': the group of rule W
    #   samepos     'person/task/position':   the group of rule X
    #   key_pos, key_block   keys of the CLOCK-POS and CLOCK-BLOCK scores
    D = dict(y=y, person=person, task=task, use=use, pos=pos, slot_block=(recno + 1) * 10 + rank, cell=ptask,
             Z={k: A.zscore(v, group, valid) for k, v in raw.items()}, C={k: 45.0 / v.shape[1] for k, v in raw.items()},
             block=(meta.recording.astype(str) + '/' + bt.block_no.astype(int).astype(str)).to_numpy(),
             samepos=np.char.add(np.char.add(ptask, '/'), pos.astype(str)),
             key_pos=np.char.add(np.char.add(task.astype(str), '/'), pos.astype(str)),
             key_block=np.char.add(np.char.add(np.char.add(task.astype(str), '/s'), session.astype(str)),
                                   np.char.add('/b', rank.astype(str))))

    lines = []
    say = lambda s='': (print(s, flush=True), lines.append(s))      # print a line and keep it for the summary file
    if dry:
        y = D['y'] = T.shuffle_within(y, ptask, use, np.random.default_rng(123))
        say('*** DRY RUN: the labels below were shuffled inside person x task before anything else ***')

    sc = all_scores(D, y)
    obs = stats(sc, y, D)
    w, x = rules(sc['BASE'], y, D)
    say(f'labelled probes {use.sum()}, persons {len(np.unique(person[use]))}, blocks {len(np.unique(D["block"][use]))}; '
        f'probes per block: positions {pos[use].min()}..{pos[use].max()}; blocks per recording x task: up to {rank.max()}')
    say(f'rule W (same block):    pairs {w[2]}, usable after mirroring {w[3]}, effective balanced pairs {w[4]:.0f}; '
        f'persons with >= {MIN_PAIRS} usable pairs: {len(w[1])}')
    say(f'rule X (same position): pairs {x[2]}, usable after mirroring {x[3]}, effective balanced pairs {x[4]:.0f}; '
        f'persons with >= {MIN_PAIRS} usable pairs: {len(x[1])}')

    # ---- label shuffles with refits --------------------------------------------------------------------------
    # full: labels shuffled inside each block.  kept: labels shuffled among the probes at the same position,
    # inside person x task.  One row per shuffle, one column per (model, kind).
    full = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one_shuffle)(SEED + i, D['block'], D) for i in range(n_perm)))
    kept = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one_shuffle)(SEED + 100_000 + i, D['samepos'], D) for i in range(n_perm)))
    # Label-shuffle p-value: the share of shuffles that reach the observed value, with the usual +1 correction.
    # WITHDRAWN AS INVALID at the v3 stage (revision_v3/EVALUATION_ASSUMPTIONS.md, Sec. 4; see the module
    # docstring).  The values are computed, printed and saved here only because this is the code as it ran.  They
    # are not results; the paper computes no p-value.
    p_of = lambda null, v: float(((null >= v - 1e-12).sum() + 1) / (len(null) + 1))

    rows = []
    # headings of the printed tables (strings of the earlier analysis, unchanged; the p-values they name are the
    # withdrawn ones)
    titles = {'usual': 'usual scoring (AUROC inside person x task)',
              'W': 'RULE W: same block, mirror-balanced        <- primary; p from the within-block shuffle',
              'X': 'RULE X: same position, mirror-balanced     p from the same-position shuffle',
              'W_person_mean': 'rule W, plain mean over persons', 'X_person_mean': 'rule X, plain mean over persons'}
    for kind in KINDS:
        say(f'\n== {titles[kind]} ==')
        say('model                    observed   within-block shuffle            same-position shuffle')
        for k in MODELS + [DIFF]:
            # observed value, and its values under the two kinds of shuffle: (n_perm,) each
            o, a, b = obs[(k, kind)], full[(k, kind)], kept[(k, kind)]
            say(f'{k:23s}  {o:+.3f}     {a.mean():+.3f} +/- {a.std():.3f}  p = {p_of(a, o):.3f}      '
                f'{b.mean():+.3f} +/- {b.std():.3f}  p = {p_of(b, o):.3f}')
            rows.append(dict(model=k, scoring=kind, observed=o, within_block_null_mean=a.mean(), within_block_null_sd=a.std(),
                             p_within_block=p_of(a, o), same_position_null_mean=b.mean(), same_position_null_sd=b.std(),
                             p_same_position=p_of(b, o)))

    # ---- check 1: reports that depend only on the clock, scores that are only a noisy clock ------------------
    # Reports are drawn with log-odds = the person's own level + a clock effect eta; the score is a clock plus
    # noise and uses no EEG.  Within a person, all four clocks are functions of the position or of the block
    # alone, the kind of effect that the rules are built to cancel.
    say('\n== simulation on the real probe layout: reports depend only on the clock, the score is only a clock ==')
    idx = np.flatnonzero(use)
    # every person's share of mind-wandering reports, kept inside [0.05, 0.95], as the person's level (log-odds)
    base = {p: np.clip(y[use & (person == p)].mean(), 0.05, 0.95) for p in np.unique(person[use])}
    off = np.array([logit(base[p]) for p in person[idx]])
    q, mid = pos[idx].astype(float), (rank[idx] == 2).astype(float)    # position; 1 for the second block of a task
    noise = lambda sd: sd * rng.standard_normal(len(idx))
    steep = dict(zip(np.unique(person[use]), np.abs(rng.normal(1.0, 0.8, len(base)))))   # one slope per person
    st = np.array([steep[p] for p in person[idx]])
    # case -> (clock effect on the log-odds of a report, clock score with noise)
    cases = {'reports rise steadily in the block': (lambda: 0.15 * (q - 5.0), lambda: q + noise(3.0)),
             'reports commonest at both ends of the block': (lambda: 0.12 * (q - 5.0) ** 2 - 0.8, lambda: (q - 5.0) ** 2 + noise(6.0)),
             'reports commonest in the middle block': (lambda: 0.9 * mid - 0.3, lambda: mid + noise(1.0)),
             'steady rise whose strength differs by person': (lambda: 0.2 * st * (q - 5.0), lambda: st * q + noise(3.0))}
    sim_rows = []
    for name, (eta, score) in cases.items():
        v = []
        for _ in range(24 if dry else 300):          # simulated datasets per case
            ys = np.full(n, np.nan)
            ys[idx] = (rng.random(len(idx)) < expit(off + eta())).astype(float)       # simulated reports
            s = np.full(n, np.nan)
            s[idx] = score()                                                           # simulated clock score
            ws, xs = rules(s, ys, D)
            v.append((float(A.person_auc(s, ys, person, task, use).mean()), ws[0], xs[0]))
        v = np.array(v)                              # (datasets, 3): usual, W, X
        say(f'   {name:46s} usual {v[:, 0].mean():.3f}   rule W {v[:, 1].mean():.3f}   rule X {v[:, 2].mean():.3f}')
        sim_rows.append(dict(case=name, usual=v[:, 0].mean(), rule_W=v[:, 1].mean(), rule_X=v[:, 2].mean(),
                             sd_usual=v[:, 0].std(), sd_W=v[:, 1].std(), sd_X=v[:, 2].std()))

    # ---- check 2: sensitivity ---------------------------------------------------------------------------------
    # Real labels and layout; the score is unit-variance noise plus a shift for the mind-wandering probes.
    say('\n== sensitivity (noise scores with an injected effect of known size) ==')
    yy = np.where(use, y, 0.0)

    def stat_for(auc_true, r):
        """W and X of a noise score whose true AUROC is ``auc_true``.

        Two unit-variance normal distributions that are d apart have the AUROC Phi(d / sqrt(2)); hence the shift
        d = sqrt(2) * Phi^-1(auc_true) for the probes with label 1.
        """
        s = norm.ppf(auc_true) * np.sqrt(2) * yy + r.standard_normal(n)
        ws, xs = rules(s, y, D)
        return ws[0], xs[0]
    null0 = np.array([stat_for(0.5, rng) for _ in range(100 if dry else 1000)])       # (draws, 2): no effect
    thr = np.quantile(null0, 0.95, axis=0)           # (2,) the value that 5 % of the no-effect scores exceed
    power = []
    for a_true in (0.52, 0.54, 0.56, 0.58, 0.60, 0.62):
        # share of draws with an effect in which W, and X, exceed that value
        hit = np.mean([np.array(stat_for(a_true, rng)) > thr for _ in range(50 if dry else 300)], axis=0)
        power.append(dict(true_auroc=a_true, detected_W=hit[0], detected_X=hit[1]))
        say(f'   true AUROC {a_true:.2f}: detected by rule W {100 * hit[0]:.0f}% of the time, by rule X {100 * hit[1]:.0f}%')
    say(f'   (for a score that owes nothing to the other people\'s labels; chance spread +/- {null0[:, 0].std():.3f} and '
        f'+/- {null0[:, 1].std():.3f})')

    # ---- descriptives used for the figures -------------------------------------------------------------------
    # BASE is (probes, 9 regions x 5 bands), z-scored; band 2 is alpha and band 3 is beta; mean over the regions
    alpha = D['Z']['BASE'].reshape(n, 9, 5)[:, :, 2].mean(axis=1)
    beta = D['Z']['BASE'].reshape(n, 9, 5)[:, :, 3].mean(axis=1)
    df = pd.DataFrame(dict(task=task, pos=pos, session=session, rank=rank, y=y, alpha=alpha, beta=beta))[use]
    agg = dict(n=('y', 'size'), mw_rate=('y', 'mean'), alpha_z=('alpha', 'mean'), beta_z=('beta', 'mean'))
    by_pos = df.groupby(['task', 'pos']).agg(**agg).reset_index()
    by_block = df.groupby(['task', 'session', 'rank']).agg(**agg).reset_index()
    say('\n== share of mind-wandering reports (and mean global alpha, z) by position in the block ==')
    for t, g in by_pos.groupby('task'):
        say(f'   {t:5s} ' + '  '.join(f'{int(r.pos)}: {r.mw_rate:.2f} ({r.alpha_z:+.2f})' for r in g.itertuples()))
    say('== the same by session and block ==')
    for t, g in by_block.groupby('task'):
        say(f'   {t:5s} ' + '  '.join(f's{int(r.session)}b{int(r.rank)}: {r.mw_rate:.2f} ({r.alpha_z:+.2f})' for r in g.itertuples()))

    if dry:
        say('\n*** DRY RUN finished; nothing saved ***')
        return
    # clock_proof.csv holds the withdrawn p-values (columns p_within_block and p_same_position)
    pd.DataFrame(rows).to_csv(RES / 'clock_proof.csv', index=False)
    per = {}
    for k in MODELS:
        ws, xs = rules(sc[k], y, D)
        per[f'{k} | W'], per[f'{k} | X'] = ws[1], xs[1]                # per-person values of both rules
    pd.DataFrame(per).to_csv(RES / 'clock_proof_per_person.csv')
    full.to_csv(RES / 'clock_proof_null_within_block.csv', index=False)
    kept.to_csv(RES / 'clock_proof_null_same_position.csv', index=False)
    pd.DataFrame(power).to_csv(RES / 'clock_proof_power.csv', index=False)
    pd.DataFrame(sim_rows).to_csv(RES / 'clock_proof_simulation.csv', index=False)
    by_pos.to_csv(RES / 'descriptive_by_position.csv', index=False)
    by_block.to_csv(RES / 'descriptive_by_block.csv', index=False)
    (RES / 'clock_proof_summary.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
