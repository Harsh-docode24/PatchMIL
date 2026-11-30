"""Training and checkpoint selection of the PatchMIL study: one fit per condition, fold and seed (paper Sec. III).

Commented edition (30 Nov 2026) of ``revision_v5_architecture/src/train_v5.py``.  The executable code is identical
to the as-run file (``as_run/revision_v5_architecture/src/train_v5.py``); only comments and docstrings differ
(``verify_same_code.py``).  Every fit stored the SHA-256 of the as-run file (65af67bf...68ed) in its
``complete.json``.  That hash is taken over the bytes of the file, comments included, so this commented file has
another hash: to resume or extend the stored fits, run the as-run file (see "Fingerprint" below).

What this file does (paper Sec. III, "Training and checkpoint selection" and "Splits and metric")
--------------------------------------------------------------------------------------------------
A *fit* trains one condition (A full PatchMIL, B mean pooling, C gated attention pooling, D phase ablation,
E EEGNet; ``patchmil_v5.CONDITIONS``) on one fold with one seed.  Each dataset has 5 conditions x 6 folds x
3 seeds = 90 fits; the study has 180.  For one fit (function ``fit``):

1. Loss.  Binary cross-entropy on the bag logit.  Every training person carries the same total weight: a bag of
   unit u weighs n_bar / n_u (``unit_weights``).  The person is the identity unit in the Jin dataset and the
   participant in the auditory dataset (code name mmn).
2. Optimisation.  40 epochs of minibatches of 16 bags, in float32, at a constant learning rate, without early
   stopping and without gradient clipping.  A-D use AdamW, EEGNet uses Adam and its max-norm constraints.
3. After every epoch the validation bags are scored in eval mode: the usual AUROC (Eq. (11); ``macro_usual``)
   and the NLL.  The state of the model after every epoch is kept in memory.
4. Checkpoint selection (Eq. (10); ``select_epoch``).  The kept epoch maximises the centred 3-epoch running mean
   of the validation usual AUROC among epochs 6-40.  The rule was fixed before any assessment in this study.
5. The kept state is saved, its logits on the training, validation and assessment bags are written, and the
   saved file is loaded again into a new model to check that it reproduces the assessment logits (replay).

This file computes no score on the assessment bags.  It writes their logits once, from the kept state, exactly as
the model returns them (scores are never reversed).  The scores of the paper are computed from these logits by
``evaluate_v5.py``.

Settings (read from ``RUN_MATRIX_JIN.json`` / ``RUN_MATRIX_MMN.json``; the same in both, except the fold seed)
--------------------------------------------------------------------------------------------------------------
=============================  ===================================================  =========================
run-matrix entry               value                                                used in
=============================  ===================================================  =========================
optim.patchmil (A-D)           AdamW, learning rate 5e-4, weight decay 1e-4         ``make_optimizer``
optim.eegnet (E)               Adam, learning rate 1e-3, weight decay 0             ``make_optimizer``
microbatch, accumulate         16 bags, 1 (one optimiser step per minibatch)        ``fit``
schedule.max_epochs            40 (early_stopping: null)                            ``fit``
schedule.selection_rule        smoothed_validation_usual_auroc                      ``select_epoch``
schedule.first_eligible_epoch  6                                                    ``select_epoch``
schedule.train_fit_epochs      5, 10, 20, 30, 40 (training-fit diagnostic)          ``fit``
eval_batch                     32 bags per forward pass without gradients           ``predict``
seeds                          0, 1, 2                                              ``main``
fold_seed                      20261116 (Jin), 20261117 (auditory)                  ``load_dataset``
=============================  ===================================================  =========================

Dropout (0.1 in A-D, 0.25 in EEGNet) is a default of the model classes in ``patchmil_v5.py``, not a setting here.
Why 40 epochs and this selection rule: the study protocol, Part J, section J5; the auditory fits use the same
schedule (Part M, section M4).  "The protocol" in these comments is the protocol file of the study folder, which is
also in ``as_run/revision_v5_architecture/``.

What the conditions share for a seed (paper Sec. III: "Per seed, B-D start from A's encoder initialisation and
all models share one batch order")
----------------------------------------------------------------------------------------------------------
* Initial weights.  ``fit`` calls ``torch.manual_seed(seed)`` and builds the model on the CPU before anything
  else draws from torch's generator.  The constructor of ``PatchMIL`` creates the encoder first.  With the same
  seed and the same number of electrodes, the encoders of A, B, C and D therefore draw the same initial values
  (``tests/test_patchmil_v5.py``, ``test_matched_encoders``).  Nothing is copied from A's fit: the equality
  follows from the order of the random draws alone.  D makes the same draws as A throughout, so D starts from A's
  complete initial state.  B has no aggregator weights; the attention pooling of C and the classifiers of B and
  C start from other values than A's classifier.  (Study record: ``ARCHITECTURE_FIDELITY.md``, corrections log of
  18 Nov 2026; checked again on the CPU for 64 and 128 electrodes and seeds 0-2 when these comments were written
  and reviewed.  Checks by AI assistants are not a human review.)  EEGNet (E) has a different encoder; it shares
  the seed and the minibatch order only.
* Minibatch order.  A separate NumPy generator, ``np.random.default_rng(seed)``, draws one permutation of the
  training bags per epoch and is used for nothing else.  The order therefore depends only on the seed and on the
  number of training bags of the fold, and is the same for all five conditions.
* Each condition trains its own weights from there on.  Dropout masks are drawn from torch's generators during
  training and are not controlled separately.

Fingerprint, ledger and resumption (``fingerprint``, ``main``)
--------------------------------------------------------------
* Fingerprint.  Before the first fit, ``main`` computes five SHA-256 hashes: the files ``patchmil_v5.py``,
  ``train_v5.py`` and ``data_<dataset>.py``, the content of the run matrix, and the inputs of the data module
  (manifests and the array hashes listed in the cache manifest).  Every fit stores them in ``complete.json``.
* Resumption.  A fit whose folder already holds ``complete.json`` is not repeated.  If its stored fingerprint
  differs from the present one, or if it was a diagnostic fit, the run stops with an error and no fit is mixed.
* Ledger.  ``runs/<dataset>/ledger.jsonl`` receives one line per attempt: the record of a completed fit, or
  ``status='FAILED'`` with the error.  A failed fit is tried once more without any change; a second failure is
  final (run matrices, "failure_rule"; protocol J9).  The two ledgers of the study, as stored, hold 90 lines
  each, all first attempts with status "complete".  The ledger lines of the Jin fits that were lost on
  18 Nov 2026 were lost with them (Addendum 3).
* Replay.  Inside ``fit``, the checkpoint file just written is loaded into a newly built model and run on the
  assessment bags.  The fit counts as complete only if these logits equal the saved ones within 1e-4.

Inputs
------
``RUN_MATRIX_<DATASET>.json`` in the study folder (the parent of ``src/``); ``data_jin.py`` or ``data_mmn.py``
with the bag caches and manifests they read; ``patchmil_v5.py`` (the models).

Outputs, in ``runs/<dataset>/<condition>/<split>_seed<seed>/``
--------------------------------------------------------------
history.csv
    One row per epoch.  ``train_loss``: unit-weighted mean training loss in nats, measured in train mode while
    the weights change.  ``steps``: optimiser steps.  ``grad_norm_median``: median gradient norm over the steps.
    ``validation_nll``, ``validation_usual_auroc``, ``validation_logit_sd``: eval mode, validation bags.
    ``seconds``: time since training started.  ``head_rates_block0/1`` (condition A only): the eight
    head-specific phase rates r_h of each relation block.  ``selection_criterion``: the smoothed validation usual
    AUROC of Eq. (10).  ``train_usual_auroc``, ``train_nll``, ``train_logit_sd``: the stored state scored in eval
    mode on the training bags, at epochs 5, 10, 20, 30, 40 and at the kept epoch only.
validation_logits_per_epoch.npz
    ``logits`` (epochs, validation bags) float32, with ``item`` and ``label`` of the bags.  Together with the
    cells of these bags (from the dataset) the selection can be recomputed without the model.
predictions.csv
    Logits of the kept state for the training, validation and assessment bags (all in eval mode); columns
    split, item, unit, label, logit, n_valid_instances.
checkpoint.pt
    The kept state (``state``) with condition, split, seed and epoch.
complete.json
    The record of the fit: kept epoch, criterion, diagnostics, parameters, time, replay difference, fingerprint.

Run (from the study folder ``revision_v5_architecture/``)
---------------------------------------------------------
::

    python src/train_v5.py --dataset mmn       every fit of RUN_MATRIX_MMN.json that is not complete
    python src/train_v5.py --dataset jin       every fit of RUN_MATRIX_JIN.json that is not complete
    python src/train_v5.py --dataset jin --only A_full --splits fold0 --seeds 0

In the study the 90 auditory fits ran first, then the 90 Jin fits (``run_all_fits.sh``; protocol Addendum 1).
The Jin run was interrupted on 18 Nov 2026 and resumed with the same code, run matrix, seeds and rules
(Addendum 3).

Terms and symbols in the comments
---------------------------------
The code says "instance" for a segment (instance) of a bag and "channel" for an electrode.  B bags in a
minibatch (16 in training), N = 5 segments per bag, E electrodes (64 auditory, 128 Jin), L = 256 samples per 2-s
segment at 128 Hz.  A *unit* is the independent person: an identity unit (Jin) or a participant (auditory).  A
*cell* is the group of bags inside which the usual AUROC ranks: identity unit x task (Jin), participant x
recording (auditory).
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

# The sibling modules (patchmil_v5, data_jin, data_mmn) are imported by name, so src/ must be on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import patchmil_v5 as P                  # noqa: E402

# The study folder revision_v5_architecture/: the run matrices are read from it and runs/ is written into it.
V5 = Path(__file__).resolve().parents[1]
# A cell enters the usual AUROC only with at least 4 bags of each class (paper Sec. III, the sentence that
# introduces Eq. (11); run matrices, schedule.selection_note; protocol J8 and M4).
MIN_PER_CLASS = 4


# ------------------------------------------------------------------------------------------------- datasets
def load_dataset(name, cfg, with_eeg=True):
    """Load the bags of a dataset and its six folds, and check the folds against the run matrix.

    Parameters
    ----------
    name : {'jin', 'mmn'}
        'jin': the Jin dataset (mind wandering versus on task, 128 electrodes).  'mmn': the auditory dataset
        (code name mmn; auditory change versus repetition, 64 electrodes).
    cfg : dict
        The run matrix (``RUN_MATRIX_JIN.json`` or ``RUN_MATRIX_MMN.json``).
    with_eeg : bool
        Passed to the loader.  False loads labels, masks and tables without the EEG array.

    Returns
    -------
    ds : dict
        The dataset.  Entries used in this file: ``X`` (bags, E, N * L) float16, z-scored per electrode within
        the bag, hence without unit; ``bad`` (bags, E) bool, True for a flagged electrode; ``instance_ok``
        (bags, N) bool, True for an unmasked segment; ``time`` (N,) float32, segment midpoints in seconds;
        ``n_inst``, ``channels``, ``sfreq`` (N, E, sampling rate in Hz); ``y`` (bags,) float32 labels 0/1;
        ``unit``, ``cell`` and ``item`` (bags,).
    splits : list of dict
        Six folds, each with 'split' (name fold0 ... fold5) and the unit lists 'train', 'validation' and
        'assessment'.
    split_index : callable
        ``split_index(ds, split)`` returns the bag row numbers of the three parts of a fold.

    Notes
    -----
    The folds are not read from the run matrix.  They are computed again from the units of the loaded data and
    the fold seed (20261116 for Jin, 20261117 for the auditory dataset), and must equal the lists frozen in the
    run matrix; otherwise the assertion stops the run.  Fold f is assessed on part f, selects its epoch on part
    f + 1 (modulo 6) and trains on the other four parts (``folds`` in the data modules).
    """
    if name == 'jin':
        import data_jin as D
        # N = 5 segments: the 10 s that end 1 s before the probe (run matrix, input.jin)
        ds = D.load(n_inst=cfg['input']['jin']['instances'], with_eeg=with_eeg)
        splits = D.folds(ds['unit'], k=len(cfg['splits']['jin']), seed=cfg['fold_seed'])
        # same fold names in the same order, then the same identity units in every part of every fold
        assert [s['split'] for s in splits] == [s['split'] for s in cfg['splits']['jin']]
        for s, frozen in zip(splits, cfg['splits']['jin']):
            assert all(s[k] == frozen[k] for k in ('train', 'validation', 'assessment')), \
                'folds differ from the frozen matrix'
        return ds, splits, D.split_index
    if name == 'mmn':
        import data_mmn as D
        ds = D.load(with_eeg=with_eeg)                 # N = 5 is fixed inside the auditory loader
        splits = D.folds(ds['unit'], k=len(cfg['splits']['mmn']), seed=cfg['fold_seed'])
        # same check as for Jin: fold name and participants of every part
        for s, frozen in zip(splits, cfg['splits']['mmn']):
            assert all(s[k] == frozen[k] for k in ('split', 'train', 'validation', 'assessment')), \
                'folds differ from the frozen matrix'
        return ds, splits, D.split_index
    raise ValueError(name)


# ------------------------------------------------------------------------------------------------- scores
def unit_weights(unit):
    """Loss weight of every bag such that each unit carries the same total weight (paper Sec. III).

    Parameters
    ----------
    unit : array of str, (n,)
        Unit of every bag: the identity unit (Jin) or the participant (auditory dataset).  ``fit`` passes the
        training bags only.

    Returns
    -------
    ndarray of float32, (n,)
        Weights with mean 1 over the n bags.

    Notes
    -----
    A bag of a unit with n_u bags gets 1 / n_u, so every unit sums to 1.  Division by the mean weight then
    gives the paper's w = n_bar / n_u, where n_bar = n / (number of units) is the mean number of bags per unit:
    the mean of 1 / n_u over the bags is (number of units) / n.  With mean 1, the weighted loss has the scale of
    an unweighted mean.
    """
    counts = pd.Series(unit).map(pd.Series(unit).value_counts()).to_numpy()   # n_u of the bag's unit, (n,)
    w = 1.0 / counts
    return (w / w.mean()).astype(np.float32)


def macro_nll(logit, y, unit):
    """Negative log-likelihood in nats, averaged within each unit and then over units.

    Parameters
    ----------
    logit : ndarray, (n,)
        Bag logits.
    y : ndarray, (n,)
        Labels 0/1.
    unit : array, (n,)
        Unit of every bag.

    Returns
    -------
    float
        Mean over units of the unit's mean binary cross-entropy.

    Raises
    ------
    FloatingPointError
        If a logit is not finite.

    Notes
    -----
    Computed in float64.  ``fit`` logs it for the validation bags after every epoch and for the training bags
    at the diagnostic epochs.  It is a diagnostic: the selection rule does not use it.
    """
    if not np.all(np.isfinite(logit)):
        raise FloatingPointError('non-finite logits')
    nll = nn.functional.binary_cross_entropy_with_logits(
        torch.as_tensor(logit, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64),
        reduction='none').numpy()                                      # (n,) loss of every bag
    return float(pd.Series(nll).groupby(np.asarray(unit)).mean().mean())   # mean per unit, then over units


def macro_usual(logit, y, cell):
    """The usual AUROC (paper Eq. (11)): AUROC inside each cell, averaged over cells, then over units.

    Parameters
    ----------
    logit : ndarray, (n,)
        Bag logits.  Only their order inside a cell matters.
    y : ndarray, (n,)
        Labels 0/1.
    cell : array of str, (n,)
        Cell of every bag, named 'unit/...': identity unit / task for Jin, participant / recording (as, ac or
        ascr) for the auditory dataset.

    Returns
    -------
    float
        Mean over units of the mean AUROC of the unit's scorable cells.  NaN when no cell is scorable.

    Notes
    -----
    A cell is scorable when it holds at least ``MIN_PER_CLASS`` = 4 bags of each class.  Cells that are not
    scorable are left out, and so is a unit without any scorable cell.  Bags are ranked only against bags of
    the same cell, so a difference in logit level between people or between cells does not enter the score.
    ``fit`` uses this function for the selection criterion (validation bags) and for the training-fit
    diagnostic (training bags).
    """
    cells = {}
    for c in np.unique(cell):
        m = cell == c                                  # (n,) bool: the bags of this cell
        yy = y[m]
        if (yy == 1).sum() >= MIN_PER_CLASS and (yy == 0).sum() >= MIN_PER_CLASS:
            cells[c] = roc_auc_score(yy, logit[m])     # AUC_c of Eq. (11)
    if not cells:
        return float('nan')
    s = pd.Series(cells)                               # one AUROC per scorable cell, indexed by the cell name
    # the unit is the text before the first '/' of the cell name: mean over the cells of a unit, then over units
    return float(s.groupby(s.index.str.split('/').str[0]).mean().mean())


# ------------------------------------------------------------------------------------------------- batches
def batch(ds, rows, device, sl=None):
    """Assemble the model inputs of a set of bags on ``device``.

    Parameters
    ----------
    ds : dict
        Dataset from ``load_dataset``.
    rows : ndarray of int, (B,)
        Row numbers of the bags.
    device : torch.device
        Where the tensors are put.
    sl : None
        Not used.

    Returns
    -------
    x : Tensor, (B, N, E, L) float32
        Bags of segments, z-scored per electrode within the bag (no unit).  The z-score is taken before this
        point: by ``data_jin.load`` for Jin, and for the auditory dataset by ``mmn_bags.py``, which wrote the
        cache.
    instance_ok : bool Tensor, (B, N)
        True for unmasked segments.  Every segment of an auditory bag is unmasked; Jin bags can have masked
        segments.
    channel_ok : bool Tensor, (B, E)
        True for electrodes that are not flagged.
    tt : Tensor, (B, N) float32
        Midpoint of every segment in seconds, relative to the target trigger (auditory: -7, -5, -3, -1, +1) or
        to the onset t0 of the probe's first question (Jin: -10, -8, -6, -4, -2).  The same for every bag of a
        dataset.

    Notes
    -----
    The four tensors are in the order of the first four arguments of ``PatchMIL.forward`` and
    ``EEGNetBag.forward``, so a model is called as ``model(*batch(...))``.
    """
    n, e = ds['n_inst'], ds['channels']                # N segments, E electrodes
    # stored as float16, (B, E, N * L); the model runs in float32
    x = torch.from_numpy(np.ascontiguousarray(ds['X'][rows])).to(device).float()
    # the N * L samples of an electrode are consecutive in time: (B, E, N * L) -> (B, E, N, L) -> (B, N, E, L)
    x = x.reshape(len(rows), e, n, -1).permute(0, 2, 1, 3)
    channel_ok = torch.from_numpy(~ds['bad'][rows]).to(device)          # (B, E); 'bad' marks flagged electrodes
    instance_ok = torch.from_numpy(ds['instance_ok'][rows]).to(device)  # (B, N)
    tt = torch.from_numpy(ds['time']).to(device)[None].expand(len(rows), -1)   # (N,) -> (B, N), seconds
    return x, instance_ok, channel_ok, tt


@torch.no_grad()
def predict(model, ds, rows, device, cfg):
    """Logits of a set of bags in eval mode, without gradients.

    Parameters
    ----------
    model : PatchMIL or EEGNetBag
        The model.  It is left in eval mode; ``fit`` switches back to train mode at the start of each epoch.
    ds : dict
        Dataset from ``load_dataset``.
    rows : ndarray of int, (n,)
        Row numbers of the bags.
    device : torch.device
    cfg : dict
        Run matrix; ``cfg['eval_batch']`` (32) bags are passed at a time.

    Returns
    -------
    ndarray of float32, (n,)
        One logit per bag, in the order of ``rows``.  An empty array if ``rows`` is empty.

    Notes
    -----
    Every logit that a fit scores or stores comes from this function: the validation logits after each epoch,
    the training-fit diagnostic, the saved predictions and the replay.  (The training steps call the model
    directly, in train mode.)  The record (``RESULTS_REPORT.md``, checkpoint replay;
    ``logs/replay_mmn_cpu_note.txt`` in the study folder) notes one consequence of eval mode without gradients
    in PyTorch 2.7.1: the electrode-relation layer of the encoder (A-D) then runs through a fused path whose
    GELU is the tanh approximation on the GPU and the exact function on the CPU, whereas training (train mode)
    used the exact function.  The same checkpoint therefore gives slightly different logits on the two devices
    (up to 3.3e-3 in the auditory fits and up to 0.0128 in the Jin fits; ``ARCHITECTURE_FIDELITY.md``, corrections
    log).  The saved predictions are those of the training GPU.
    """
    model.eval()                         # dropout off; EEGNet's batch normalisation uses its running statistics
    out = []
    for i in range(0, len(rows), cfg['eval_batch']):
        out.append(model(*batch(ds, rows[i:i + cfg['eval_batch']], device)).float().cpu())   # (<= 32,)
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def family_of(condition):
    """Model family of a condition, 'eegnet' (E) or 'patchmil' (A-D): the key into the run matrix's ``optim``."""
    return 'eegnet' if condition == 'E_eegnet' else 'patchmil'


def make_optimizer(model, hp):
    """Build the optimiser of a model family from the run matrix.

    Parameters
    ----------
    model : nn.Module
        The model; all its parameters are passed to the optimiser.
    hp : dict
        ``cfg['optim'][family]``.  'patchmil': AdamW, learning rate 5e-4, weight decay 1e-4.  'eegnet': Adam,
        learning rate 1e-3, weight decay 0.

    Returns
    -------
    torch.optim.Optimizer

    Notes
    -----
    All other optimiser settings are PyTorch's defaults.  No learning-rate schedule is attached anywhere in
    this file, so the learning rate is constant over the 40 epochs.
    """
    if hp['optimizer'] == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    if hp['optimizer'] == 'adam':
        return torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    raise ValueError(f"unknown optimizer {hp['optimizer']!r}")


def fingerprint(cfg, dataset):
    """SHA-256 hashes of everything a fit depends on: code, run matrix and data.

    Parameters
    ----------
    cfg : dict
        The run matrix.
    dataset : {'jin', 'mmn'}

    Returns
    -------
    dict of str
        Five hashes:

        ``'patchmil_v5.py'``, ``'train_v5.py'``, ``'data_<dataset>.py'``
            The bytes of the model, training and data modules in ``src/``.
        ``'run_matrix'``
            The run matrix as parsed, written again as JSON with sorted keys.  It covers conditions, seeds,
            folds, schedule and optimiser settings, and does not depend on the layout of the JSON file.
        ``'data'``
            The dict returned by the data module's own ``fingerprint()``: SHA-256 of the manifests the loader
            reads and of the array hashes listed in the cache manifest.  The EEG arrays themselves are not
            hashed again here.

    Notes
    -----
    ``fit`` stores this dict in ``complete.json``.  On a later start, ``main`` reuses a finished fit only if its
    stored fingerprint equals the present one, and stops otherwise.  Results made with different code, data or
    settings can therefore not end up in one run folder.  The file hashes include comments: this is why the
    as-run files were left untouched and the comments are in a separate edition.
    """
    import hashlib
    src = Path(__file__).resolve().parent
    # both branches of the conditional give f'data_{dataset}.py': data_jin.py or data_mmn.py
    files = ['patchmil_v5.py', 'train_v5.py', 'data_jin.py' if dataset == 'jin' else f'data_{dataset}.py']
    h = {f: hashlib.sha256((src / f).read_bytes()).hexdigest() for f in files}
    h['run_matrix'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    mod = __import__('data_jin' if dataset == 'jin' else f'data_{dataset}')     # the data module, by name
    h['data'] = hashlib.sha256(json.dumps(mod.fingerprint(), sort_keys=True).encode()).hexdigest()
    return h


def select_epoch(history, sched):
    """Choose the kept epoch from the validation history (paper Eq. (10)).

    Parameters
    ----------
    history : list of dict
        One entry per epoch, in order, each with 'validation_usual_auroc'.
    sched : dict
        ``cfg['schedule']``.  'selection_rule' is 'smoothed_validation_usual_auroc' in both run matrices;
        'first_eligible_epoch' is 6.

    Returns
    -------
    epoch : int
        The kept epoch, counted from 1.
    criterion : list of float
        The criterion of every epoch, eligible or not (NaN under the rule 'final_epoch').

    Notes
    -----
    'smoothed_validation_usual_auroc'.  The criterion of epoch q is the mean of the validation usual AUROC over
    Omega_q = {q - 1, q, q + 1} within [1, number of epochs].  At the two ends the window has two epochs, so
    the criterion of epoch 40 averages epochs 39 and 40 (protocol Addendum 4).  The kept epoch is the eligible
    epoch (6 or later) with the highest criterion.  The criterion of epoch 6 includes the AUROC of epoch 5.

    Three cases are not in Eq. (10): a NaN epoch is ignored inside its window; ties go to the earliest epoch;
    and if no eligible epoch has a finite criterion (also when fewer epochs were run than the first eligible
    one), the last epoch is kept.  No validation usual AUROC was NaN in the 180 fits.

    Why this rule (protocol J5): the validation usual AUROC of a single epoch is noisy, so it is smoothed over
    neighbouring epochs, and the first five epochs are not eligible so that an untrained state cannot be chosen
    by noise.  The criterion is the same quantity as the primary score and does not depend on the level of the
    logits.  Only the fit's own validation people enter; the assessment bags play no part.

    'final_epoch' keeps the last epoch.  No fit of the study used it.
    """
    rule = sched['selection_rule']
    n = len(history)                                   # epochs run (40 in every fit of the study)
    if rule == 'final_epoch':
        return n, [float('nan')] * n
    assert rule == 'smoothed_validation_usual_auroc', rule
    v = np.array([h['validation_usual_auroc'] for h in history], float)   # (n,); v[e] belongs to epoch e + 1
    crit = []
    for e in range(n):                                 # e is the 0-based index of epoch q = e + 1
        w = v[max(0, e - 1):min(n, e + 2)]             # the window Omega_q, cut at the first and the last epoch
        crit.append(float(np.nanmean(w)) if np.isfinite(w).any() else float('nan'))
    crit = np.array(crit)
    first = sched['first_eligible_epoch'] - 1          # 0-based index of the first eligible epoch (epoch 6 -> 5)
    elig = np.arange(n) >= first
    if not np.isfinite(crit[elig]).any():
        return n, crit.tolist()                        # nothing to choose from: the last epoch
    c = np.where(elig & np.isfinite(crit), crit, -np.inf)   # epochs that are not eligible or NaN cannot win
    return int(np.flatnonzero(c == c.max())[0]) + 1, crit.tolist()   # first maximum = earliest epoch; 1-based


# ------------------------------------------------------------------------------------------------- one fit
def fit(condition, split, seed, cfg, ds, split_index, device, out, max_epochs=None, train_rows=None, fp=None):
    """Train one condition on one fold with one seed, select the kept epoch, write the outputs and replay them.

    Parameters
    ----------
    condition : str
        A key of ``patchmil_v5.CONDITIONS`` ('A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet').
    split : dict
        One fold: 'split' (its name) and the unit lists 'train', 'validation', 'assessment'.
    seed : int
        Seed of the initial weights and of the minibatch order (0, 1 or 2 in the study).
    cfg : dict
        The run matrix.
    ds : dict
        Dataset from ``load_dataset``.
    split_index : callable
        Returns the bag row numbers of the three parts of ``split``.
    device : torch.device
    out : pathlib.Path
        Folder of the fit, ``runs/<dataset>/<condition>/<split>_seed<seed>/``.
    max_epochs : int, optional
        Shorter epoch budget, for diagnostics.  The fits of the study do not pass it and run 40 epochs.
    train_rows : array of int, optional
        Restricts training to a subset of the training bags, for diagnostics.  The fits of the study do not
        pass it.
    fp : dict, optional
        Fingerprint from ``fingerprint``; stored in ``complete.json``.

    Returns
    -------
    dict
        The record that is also written to ``complete.json``.

    Raises
    ------
    FloatingPointError
        Non-finite training loss, gradient norm or logits.
    RuntimeError
        The saved checkpoint does not reproduce the saved assessment logits within 1e-4.

    Notes
    -----
    The steps are, in this order: seed and build the model; 40 epochs of weighted cross-entropy training, with
    validation logits and a copy of the state after every epoch; epoch selection (``select_epoch``);
    training-fit diagnostic of stored states; predictions of the kept state; files; replay check; record.

    The assessment bags are touched twice, both times after the epoch has been selected: for the saved
    predictions and for the replay.  Their labels are only copied into ``predictions.csv``.

    ``complete.json`` is written last.  If anything fails before, the folder has no ``complete.json`` and the
    fit does not count as done, whatever other files it holds.  A fit with ``max_epochs`` or ``train_rows`` is
    marked ``diagnostic_only`` and is refused by ``main`` as a result.
    """
    out.mkdir(parents=True, exist_ok=True)
    family = family_of(condition)
    hp = cfg['optim'][family]                  # optimiser, learning rate, weight decay, microbatch, accumulate
    sched = cfg['schedule']                    # epochs, selection rule, first eligible epoch, diagnostic epochs
    cap = max_epochs or sched['max_epochs']            # 40 unless a diagnostic call passes max_epochs
    idx = split_index(ds, split)                       # bag row numbers: 'train', 'validation', 'assessment'
    if train_rows is not None:
        assert set(train_rows) <= set(idx['train'])    # a diagnostic subset may only hold training bags
        idx = dict(idx, train=np.asarray(train_rows))
    # --- seeds.  torch.manual_seed seeds torch's generators; the initial weights are drawn from the CPU
    # generator when the model is built below (P.build).
    torch.manual_seed(seed)
    np.random.seed(seed)                               # global NumPy generator; nothing in this file draws from it
    # A generator of its own for the minibatch order.  It is used only for the permutation of each epoch, so
    # the order depends on the seed and on the number of training bags alone: for a fold and a seed, all five
    # conditions see the same bags in the same minibatches.
    rng = np.random.default_rng(seed)
    # Built on the CPU right after seeding, then moved.  PatchMIL creates its encoder first, so A, B, C and D
    # draw the same initial encoder values for a seed (tests: test_matched_encoders); D draws as A throughout.
    model = P.build(condition, channels=ds['channels'], sfreq=ds['sfreq']).to(device)
    opt = make_optimizer(model, hp)
    w_train = unit_weights(ds['unit'][idx['train']])   # (n_train,) float32, mean 1; from the training bags alone
    y_all = torch.from_numpy(ds['y'])                  # (bags,) float32 labels of the whole dataset, by row number
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()           # so that peak_gpu_memory_mb below belongs to this fit
    history, states, val_logits, t0 = [], [], [], time.time()
    mb, acc = hp['microbatch'], hp['accumulate']       # 16 bags per minibatch, 1 minibatch per optimiser step
    # the state before the first step, on the CPU: reference for tensors_changed_from_initial
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # labels, units and cells of the validation bags, for the scores after every epoch
    yv, uv, cv = ds['y'][idx['validation']], ds['unit'][idx['validation']], ds['cell'][idx['validation']]
    for epoch in range(1, cap + 1):
        model.train()                                  # predict() left it in eval mode after the previous epoch
        order = rng.permutation(len(idx['train']))     # (n_train,) positions in the training part, new every epoch
        total, seen, gnorms = 0.0, 0.0, []             # sum of weighted losses, sum of weights, gradient norms
        opt.zero_grad(set_to_none=True)
        # minibatches per epoch; the last one is smaller when n_train is not a multiple of mb
        n_steps = math.ceil(len(order) / mb)
        for step, i in enumerate(range(0, len(order), mb)):
            sel = order[i:i + mb]                      # positions within the training part, (B,)
            rows = idx['train'][sel]                   # the same bags as row numbers of the dataset
            logit = model(*batch(ds, rows, device))    # (B,)
            w = torch.from_numpy(w_train[sel]).to(device)   # (B,) weights n_bar / n_u
            loss_each = nn.functional.binary_cross_entropy_with_logits(
                logit.float(), y_all[rows].to(device), reduction='none')   # (B,) nats
            # Weighted sum divided by the nominal batch mb * acc = 16, not by the number of bags present: every
            # bag enters every step with the factor w / 16, also in a smaller last minibatch.  The same divisor
            # keeps the scale if the microbatch is halved and accumulation doubled (run matrices, failure_rule).
            loss = (loss_each * w).sum() / (mb * acc)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite training loss at epoch {epoch}, step {step}')
            loss.backward()                            # gradients add up over `acc` minibatches
            # for history.csv: weighted mean loss of the epoch, measured in train mode while the weights change
            total, seen = total + float((loss_each.detach() * w).sum()), seen + float(w.sum())
            # optimiser step after every `acc` minibatches and after the last minibatch of the epoch
            if (step + 1) % acc == 0 or step + 1 == n_steps:
                # with an infinite limit this call only returns the norm of the whole gradient; nothing is scaled
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))      # measures, never clips
                if not torch.isfinite(gn):
                    raise FloatingPointError(f'non-finite gradient norm at epoch {epoch}, step {step}')
                gnorms.append(float(gn))
                opt.step()
                opt.zero_grad(set_to_none=True)
                if family == 'eegnet':
                    # EEGNet's max-norm constraints after every step: depthwise spatial filters 1.0, classifier 0.5
                    model.apply_max_norm()
        # --- end of the epoch: validation logits in eval mode, (n_validation,)
        vl = predict(model, ds, idx['validation'], device, cfg)
        val_logits.append(vl.astype(np.float32))       # kept for validation_logits_per_epoch.npz
        # every epoch's state is kept on the CPU, so that the epoch can be chosen after training has ended
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        # 'seconds' is the time since training started (t0), validation passes included
        row = dict(epoch=epoch, train_loss=total / max(seen, 1e-9), steps=len(gnorms),
                   grad_norm_median=float(np.median(gnorms)),
                   validation_nll=macro_nll(vl, yv, uv), validation_usual_auroc=macro_usual(vl, yv, cv),
                   validation_logit_sd=float(np.std(vl)),
                   seconds=round(time.time() - t0, 1))
        if condition == 'A_full':
            # head-specific phase rates r_h = 0.25 + 1.75 sigmoid(rho_h) after this epoch, 8 per relation block
            # (paper Sec. II-B below Eq. (5)); the range reported in the paper is read from these columns
            for b, r in enumerate(model.relations):
                row[f'head_rates_block{b}'] = ' '.join(
                    f'{v:.3f}' for v in (0.25 + 1.75 * r.rate_logits.detach().sigmoid()).cpu().tolist())
        history.append(row)
    seconds = time.time() - t0                         # training and per-epoch validation; nothing after this line
    # --- checkpoint selection, Eq. (10): from the validation history alone
    best_epoch, crit = select_epoch(history, sched)
    for h, c in zip(history, crit):
        h['selection_criterion'] = c
    best_state = states[best_epoch - 1]                # epochs count from 1
    # Number of floating-point tensors of the kept state that differ from the initial state: a record that
    # training changed the weights.  In the 180 fits all tensors changed (A 62, B 31, C 37, E 18) except in D
    # (60 of 62): its two rate_logits are not trained and stay at zero.
    changed = sum(int(not torch.equal(initial[k], v)) for k, v in best_state.items() if v.dtype.is_floating_point)
    # training fit of the stored states (eval mode, training bags): a learning diagnostic, never used for selection
    yt, ut, ct = ds['y'][idx['train']], ds['unit'][idx['train']], ds['cell'][idx['train']]
    fitcheck = {}
    # the declared epochs (5, 10, 20, 30, 40) that were run, and the kept epoch
    for e in sorted({e for e in sched['train_fit_epochs'] if e <= len(states)} | {best_epoch}):
        model.load_state_dict(states[e - 1])
        lt = predict(model, ds, idx['train'], device, cfg)             # (n_train,)
        fitcheck[e] = dict(train_usual_auroc=macro_usual(lt, yt, ct), train_nll=macro_nll(lt, yt, ut),
                           train_logit_sd=float(np.std(lt)))
    for h in history:
        if h['epoch'] in fitcheck:
            h.update(fitcheck[h['epoch']])             # the other epochs have empty cells in history.csv
    # --- predictions of the kept state for all three parts, in eval mode
    model.load_state_dict(best_state)
    logits = {k: predict(model, ds, idx[k], device, cfg) for k in ('train', 'validation', 'assessment')}
    if not all(np.all(np.isfinite(v)) for v in logits.values()):
        raise FloatingPointError('non-finite logits from the selected state')
    torch.save(dict(state=best_state, condition=condition, split=split['split'], seed=seed, epoch=best_epoch),
               out / 'checkpoint.pt')
    # predictions.csv: one row per bag and part.  'item' is the bag's identifier in the manifest; the logit is
    # stored as the model returned it.
    pd.concat([pd.DataFrame(dict(split=k, item=ds['item'][idx[k]], unit=ds['unit'][idx[k]],
                                 label=ds['y'][idx[k]].astype(int), logit=logits[k],
                                 n_valid_instances=ds['instance_ok'][idx[k]].sum(axis=1)))
               for k in logits]).to_csv(out / 'predictions.csv', index=False)
    # logits: (epochs, n_validation) float32, with the item and the label of every validation bag
    np.savez_compressed(out / 'validation_logits_per_epoch.npz', item=ds['item'][idx['validation']],
                        label=yv.astype(np.int8), logits=np.stack(val_logits))
    pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
    # --- replay check.  A new model is built and receives the state from the file on disk, not from memory.
    # Its assessment logits must equal the saved ones; this shows that checkpoint.pt alone reproduces the
    # assessment logits of predictions.csv on this device.  The largest absolute difference was 0.0 in all 180
    # fits.
    fresh = P.build(condition, channels=ds['channels'], sfreq=ds['sfreq']).to(device)  # replay from the saved file
    fresh.load_state_dict(torch.load(out / 'checkpoint.pt', map_location=device)['state'])
    replay = (float(np.abs(predict(fresh, ds, idx['assessment'], device, cfg) - logits['assessment']).max())
              if len(idx['assessment']) else 0.0)
    if not np.isfinite(replay) or replay > 1e-4:       # tolerance in logit units
        raise RuntimeError(f'checkpoint replay differs from the saved predictions by {replay}')
    sel = history[best_epoch - 1]                      # the history row of the kept epoch
    # train_usual_auroc_last is the diagnostic at the last epoch run (epoch 40 is one of the declared epochs)
    done = dict(condition=condition, split=split['split'], seed=seed, status='complete', epochs_run=len(history),
                selected_epoch=best_epoch,
                selection_rule=sched['selection_rule'], selection_criterion_at_selected=sel['selection_criterion'],
                validation_usual_auroc_at_selected=sel['validation_usual_auroc'],
                validation_nll_at_selected=sel['validation_nll'],
                train_loss_at_selected=sel['train_loss'], train_loss_last=history[-1]['train_loss'],
                train_usual_auroc_at_selected=fitcheck[best_epoch]['train_usual_auroc'],
                train_nll_at_selected=fitcheck[best_epoch]['train_nll'],
                train_usual_auroc_last=fitcheck.get(len(history), {}).get('train_usual_auroc'),
                tensors_changed_from_initial=changed, seconds=round(seconds, 1),
                parameters=P.count_parameters(model),
                peak_gpu_memory_mb=(round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
                                    if device.type == 'cuda' else None),
                n_train=int(len(idx['train'])), n_validation=int(len(idx['validation'])),
                n_assessment=int(len(idx['assessment'])),
                replay_max_abs_difference=replay, finished=time.strftime('%Y-%m-%d %H:%M:%S'), fingerprint=fp,
                diagnostic_only=train_rows is not None or max_epochs is not None)
    # written last: the presence of this file marks a finished fit
    (out / 'complete.json').write_text(json.dumps(done, indent=1))
    return done


# ------------------------------------------------------------------------------------------------- driver
def main():
    """Run every fit of a dataset's run matrix that is not complete yet, and keep the ledger.

    Command line: ``--dataset jin|mmn`` (required); ``--only`` conditions, ``--splits`` fold names and
    ``--seeds`` seeds restrict the fits (all of them when the option is absent); ``--runs`` is the output root
    (default ``runs/`` in the study folder).

    Notes
    -----
    Order.  Seed-major: every fold and condition for seed 0, then seed 1, then seed 2 (protocol J9), so that an
    interruption leaves complete seeds.

    Resumption.  A fit with ``complete.json`` is skipped if its stored fingerprint equals the present one.  If
    the fingerprint differs, or the stored fit was diagnostic, the run stops with an error.

    Failures.  An exception inside ``fit`` is written to the ledger with its message and the end of the
    traceback, and the fit is tried once more without any change.  A fit with two FAILED lines is skipped on
    this and on every later start (run matrices, failure_rule).  An interruption of the whole process is not such
    an exception: the fit that was running gets no ledger line and, as a rule, no ``complete.json`` (that file is
    written just before the ledger line).  The next start runs every fit without ``complete.json`` that has
    fewer than two FAILED lines.  The Jin run resumed in this way after the interruption of 18 Nov 2026, from a
    copy of the working folder that held 45 completed fits; the fits completed after that copy were lost and were
    run again (protocol Addendum 3).

    Ledger.  ``runs/<dataset>/ledger.jsonl``, one JSON line per attempt, appended as soon as the attempt ends.
    The line of a completed fit is its record: validation and training quantities, the number of assessment bags
    and the replay difference.  No assessment score is computed here.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=('jin', 'mmn'))
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--splits', nargs='*')
    ap.add_argument('--seeds', nargs='*', type=int)
    ap.add_argument('--runs', default=str(V5 / 'runs'))
    args = ap.parse_args()
    cfg = json.loads((V5 / f'RUN_MATRIX_{args.dataset.upper()}.json').read_text())
    assert cfg['dataset'] == args.dataset
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # cuDNN does not choose its convolution algorithms by timing them.  GPU training is still not guaranteed to
    # be bit-identical between runs (protocol Addendum 3).
    torch.backends.cudnn.benchmark = False
    ds, splits, split_index = load_dataset(args.dataset, cfg)          # also checks the folds against the matrix
    fp = fingerprint(cfg, args.dataset)                # computed once, before the first fit; the same for all fits
    runs = Path(args.runs) / args.dataset
    runs.mkdir(parents=True, exist_ok=True)
    ledger = runs / 'ledger.jsonl'
    # seed-major order: every condition of every split for seed 0 first, so that an interruption leaves complete
    # seeds.  --only, --splits and --seeds restrict the list; without them it holds the 90 fits of the run matrix.
    todo = [(c, s, seed) for seed in cfg['seeds'] for s in splits for c in cfg['conditions']
            if (not args.only or c in args.only) and (args.splits is None or s['split'] in args.splits)
            and (args.seeds is None or seed in args.seeds)]
    for c, s, seed in todo:
        out = runs / c / f"{s['split']}_seed{seed}"
        if (out / 'complete.json').exists():
            old = json.loads((out / 'complete.json').read_text())
            # a finished fit is reused only if code, data and run matrix are those of the present start
            if old.get('fingerprint') != fp or old.get('diagnostic_only'):
                raise RuntimeError(
                    f'{out}: an existing fit was made with different code, data or matrix; refusing to mix')
            continue
        # the ledger is read again before every fit; earlier failures of this fit count, also from earlier starts
        past = [json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
        failures = sum(1 for e in past if e['condition'] == c and e['split'] == s['split'] and e['seed'] == seed
                       and e.get('status') == 'FAILED')
        if failures >= 2:
            continue                                   # final: reported as failed, never retried again
        # at most two attempts in all: attempts 1 and 2, or attempt 2 alone after one earlier failure
        for attempt in range(failures + 1, 3):
            entry = dict(condition=c, split=s['split'], seed=seed, attempt=attempt,
                         started=time.strftime('%Y-%m-%d %H:%M:%S'))
            try:
                entry.update(fit(c, s, seed, cfg, ds, split_index, device, out, fp=fp))
            except Exception as exc:                   # recorded, never dropped
                # only the last 2000 characters of the traceback are kept
                entry.update(status='FAILED', error=f'{type(exc).__name__}: {exc}',
                             traceback=traceback.format_exc()[-2000:])
                if device.type == 'cuda':
                    torch.cuda.empty_cache()           # release cached GPU memory of the failed attempt
            with open(ledger, 'a') as fh:
                fh.write(json.dumps(entry) + '\n')
            # One line per attempt on standard output (logs/train_<dataset>.log).  'selected_value' is not a key
            # of the record, so it prints as null; the ledger has the value as selection_criterion_at_selected.
            print(json.dumps({k: entry.get(k) for k in (
                'condition', 'split', 'seed', 'attempt', 'status', 'epochs_run', 'selected_epoch',
                'selected_value', 'train_loss_at_selected', 'seconds', 'peak_gpu_memory_mb',
                'replay_max_abs_difference', 'error')}), flush=True)
            if entry.get('status') == 'complete':
                break


if __name__ == '__main__':
    main()
