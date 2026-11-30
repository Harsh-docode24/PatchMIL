"""Loader of the auditory bags and of the six people-disjoint folds (paper Sec. III).

Commented edition (30 Nov 2026) of ``revision_v5_architecture/src/data_mmn.py``.  The executable code is identical
to the as-run file (``as_run/revision_v5_architecture/src/data_mmn.py``); only comments and docstrings differ
(``verify_same_code.py``).  Each of the 90 auditory fits stored the SHA-256 of the as-run file (16731fbc...8cae).

What the file does
------------------
It hands the auditory dataset (code name mmn) to the training, control and evaluation code.  The task is auditory
change versus repetition.  The bags are built and normalised by ``src/mmn_bags.py``; this loader only reads them,
so nothing about the signal or the labels is decided here (protocol, Part M; paper Sec. III, "Auditory data" and
"Splits and metric").

Bag
    The 10 s [t - 8, t + 2) s around a target trigger at time t, at 128 Hz: 64 electrodes x 1280 samples.  The
    training code cuts it into N = 5 segments (instances) of 2 s = 256 samples.  The target starts the last
    segment.
Label
    1 = change: the target is the first stimulus after a train of exactly nine stimuli.
    0 = established repetition: the target is the tenth stimulus of a train of at least eleven.
Segment times
    The midpoints -7, -5, -3, -1, +1 s relative to the target trigger, the same for every bag.  They are the
    t_i of the phase in paper Eq. (5).
Normalisation (stored in the cache by ``mmn_bags.py``; paper Sec. II)
    Each usable electrode is centred and scaled within its own bag with the mean and the (population) standard
    deviation of its samples.  The auditory dataset has no masked segments, so these are all 1280 samples.
    Flagged electrodes are set to zero.  A near-constant electrode (standard deviation at or below 1e-9
    microvolts) would be centred, not scaled, and set to zero; no bag has one.  Amplitude changes over time
    within the bag remain.
Masks
    ``instance_ok`` is True everywhere, because the raw recordings carry no artefact annotations.  ``bad`` marks
    the electrodes flagged for the whole recording (2 electrodes in 1 of the 65 recordings; protocol, Part M1).
Independent unit
    The participant (22).  All bags of a participant fall into the same part of a fold.
Cell of the usual AUROC (paper Eq. 11)
    One participant's recording, that is participant x recording type (``as``, ``ac``, ``ascr``): 65 cells.

Inputs (written by ``python src/mmn_bags.py``)
----------------------------------------------
``manifests/mmn_bags_v5.csv``
    One row per bag (1,496 bags, 639 changes).  Columns: bag_id, stim_index, t, label, next_pos, reason, person,
    task, bag_row.
``cache/mmn_bags_v5/<person>_<task>_X.npy``
    float16, (bags of the recording, 64, 1280); already normalised.
``cache/mmn_bags_v5/<person>_<task>_bad.npy``
    bool, (64,); electrode flags of the recording.
``cache/mmn_bags_v5/manifest.json``
    Parameters and per-recording record of the cache; in this file only ``fingerprint`` reads it.

Outputs
-------
None on disk.  ``load`` returns a dictionary of arrays, ``folds`` the six folds, ``split_index`` the bag indices of
a fold, ``fingerprint`` the hashes of the inputs.

How it is used
--------------
The file is imported, not run: ``train_v5.py`` (``load_dataset('mmn', ...)``), ``controls_v5.py``,
``evaluate_v5.py``, the two auditory preflight scripts and three post-hoc scripts call ``load``;
``make_run_matrix_mmn.py`` called ``load`` and ``folds`` to freeze the folds in ``RUN_MATRIX_MMN.json``.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

V5 = Path(__file__).resolve().parents[1]                   # .../revision_v5_architecture
CACHE = V5 / 'cache' / 'mmn_bags_v5'                       # per-recording arrays written by mmn_bags.py
MANIFEST = V5 / 'manifests' / 'mmn_bags_v5.csv'            # one row per bag, in the order of the bag ids
# 64 electrodes; 128 Hz; 256 samples per 2-s segment; 5 segments per bag (RUN_MATRIX_MMN.json, "input")
CHANNELS, SFREQ, INST, N_INST = 64, 128.0, 256, 5
# Midpoint of every segment in seconds relative to the target trigger.  The bag is [t - 8, t + 2) s, so segment
# k covers [-8 + 2k, -6 + 2k) s.  The last segment, with midpoint +1 s, is the only one after the target.
INSTANCE_TIME = np.array([-7.0, -5.0, -3.0, -1.0, 1.0], np.float32)


def sha256(path):
    """SHA-256 of a file as a hexadecimal string; the file is read in blocks of 1 MiB."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(with_eeg=True):
    """Load every auditory bag in the order of the manifest.

    Parameters
    ----------
    with_eeg : bool
        False skips the EEG (``X`` is None).  ``evaluate_v5.py``, ``make_run_matrix_mmn.py`` and
        ``posthoc_mmn_transfer_v5.py`` load the dataset this way: they use the labels and the other tables, not
        the EEG.

    Returns
    -------
    dict
        With n = 1,496 bags, E = 64 electrodes, N = 5 segments and L = 256 samples per segment:

        name : str
            'mmn', the code name of the auditory dataset.
        X : float16 array (n, E, N * L) or None
            Normalised EEG, dimensionless.  The time axis runs over the whole bag (1280 samples at 128 Hz);
            ``train_v5.batch`` reshapes it to (bags, N, E, L).  Flagged electrodes are zero.
        bad : bool array (n, E)
            True for electrodes flagged for the recording of the bag (the complement of kappa_e in the paper).
        instance_ok : bool array (n, N)
            True for unmasked segments (m_i in the paper); True everywhere in this dataset.
        time : float32 array (N,)
            Segment midpoints in seconds relative to the target trigger.
        n_inst, sfreq, channels : int, float, int
            5, 128.0 Hz, 64.
        y : float32 array (n,)
            Label: 1 = change, 0 = established repetition.
        unit, identity : object arrays (n,)
            Participant ('sub-01' ... 'sub-22'), the independent unit of the folds, the loss weights and the
            resampling.  The two fields are equal.
        task : object array (n,)
            Recording type: 'as', 'ac' or 'ascr'.
        cell : object array (n,)
            'participant/recording type', the cell of the usual AUROC.
        recording : object array (n,)
            'participant_recording type', the stem of the cache files.
        item : int array (n,)
            Bag id (0 ... n - 1), the key that joins predictions to bags.
        target_time_s : float array (n,)
            Time of the target trigger in seconds from the start of the recording (used by the timing control).
        n_bad : int array (n,)
            Number of flagged electrodes of the bag.
        n_valid : int array (n,)
            Number of unmasked segments, 5 for every bag.
        table : pandas.DataFrame
            The manifest itself.

    Notes
    -----
    The loader computes no statistic.  The centring and scaling of each electrode within its bag was done by
    ``mmn_bags.py`` before the bags were stored.
    """
    man = pd.read_csv(MANIFEST)                            # one row per bag; the row order defines the bag order
    n = len(man)
    # (bags, electrodes, samples of the whole bag) = (1496, 64, 1280); float16 as stored, about 245 MB
    X = np.empty((n, CHANNELS, N_INST * INST), np.float16) if with_eeg else None
    bad = np.empty((n, CHANNELS), bool)                    # (bags, electrodes)
    # one group per recording (participant x recording type); sort=False keeps the order of the manifest
    for (person, task), g in man.groupby(['person', 'task'], sort=False):
        stem = f'{person}_{task}'
        at = g.index.to_numpy()                            # positions of this recording's bags in the output
        # the flags are per recording, (64,): the same row is repeated for all its bags
        bad[at] = np.load(CACHE / f'{stem}_bad.npy')[None, :]
        if with_eeg:
            # bag_row is the row of the bag inside the recording's own array (bags of the recording, 64, 1280)
            X[at] = np.load(CACHE / f'{stem}_X.npy', mmap_mode='r')[g.bag_row.to_numpy()]
    if with_eeg:
        # flagged electrodes carry zeros.  mmn_bags.py already stored them as zeros; the loader repeats the
        # step, so this holds whatever the cache contains.  The mask (n, E) selects whole electrode rows.
        X[bad] = 0
    return dict(
        name='mmn', X=X, bad=bad,
        instance_ok=np.ones((n, N_INST), bool),            # no segment masks in the auditory dataset
        time=INSTANCE_TIME, n_inst=N_INST, sfreq=SFREQ, channels=CHANNELS,
        y=man.label.to_numpy(np.float32),                  # 1 = change, 0 = established repetition
        unit=man.person.to_numpy(), identity=man.person.to_numpy(),   # the participant is the independent unit
        task=man.task.to_numpy(),                          # recording type: as, ac, ascr
        cell=(man.person + '/' + man.task).to_numpy(),     # cell of the usual AUROC: one participant's recording
        recording=(man.person + '_' + man.task).to_numpy(),
        item=man.bag_id.to_numpy(),
        target_time_s=man.t.to_numpy(),                    # seconds from the start of the recording
        n_bad=bad.sum(axis=1), n_valid=np.full(n, N_INST), table=man)


def folds(units, k=6, seed=20261117):
    """Six people-disjoint folds, drawn without any use of labels or scores.

    The sorted participants are shuffled once with a seeded generator and cut into ``k`` parts.  Fold f is
    assessed on part f, selects its epoch (paper Eq. 10) on part (f + 1) mod k and is trained on the other
    k - 2 parts.  Every participant is therefore assessed in exactly one fold.

    Parameters
    ----------
    units : array-like of str
        The participant of every bag; only the set of names is used.
    k : int
        Number of parts (6; protocol, Part M3).
    seed : int
        Seed of ``numpy.random.default_rng`` (20261117; protocol, Part M3 and ``fold_seed`` of
        ``RUN_MATRIX_MMN.json``).  The Jin folds are built in the same way with their own seed.

    Returns
    -------
    list of dict
        One dictionary per fold with the keys 'split' ('fold0' ... 'fold5') and 'assessment', 'validation',
        'train' (sorted lists of participants).

    Notes
    -----
    With 22 participants ``numpy.array_split`` gives parts of 4, 4, 4, 4, 3 and 3 participants.  The resulting
    lists are frozen in ``RUN_MATRIX_MMN.json``; ``train_v5.load_dataset`` stops if this function returns anything
    else.
    """
    u = np.array(sorted(set(units)))                       # sorted first, so the order of the bags has no effect
    parts = np.array_split(np.random.default_rng(seed).permutation(u), k)
    return [dict(split=f'fold{f}', assessment=sorted(parts[f].tolist()),
                 validation=sorted(parts[(f + 1) % k].tolist()),
                 train=sorted(x for j, p in enumerate(parts) if j not in (f, (f + 1) % k) for x in p.tolist()))
            for f in range(k)]


def split_index(ds, split):
    """Bag indices of the three parts of a fold.

    Parameters
    ----------
    ds : dict
        The dictionary returned by ``load``.
    split : dict
        One fold from ``folds``.

    Returns
    -------
    dict
        Keys 'train', 'validation' and 'assessment'; each value is an integer array of positions into the bags
        of ``ds``, in ascending order.  A bag belongs to a part when its participant is in the part's list.
    """
    idx = {k: np.flatnonzero(np.isin(ds['unit'], split[k])) for k in ('train', 'validation', 'assessment')}
    # no participant may appear in two parts: otherwise a score on "unseen people" would not be one
    assert not (set(split['train']) & set(split['validation'])) \
        and not (set(split['train']) & set(split['assessment'])) \
        and not (set(split['validation']) & set(split['assessment'])), 'participant leak between parts'
    return idx


def fingerprint():
    """Hashes of the inputs this loader reads.

    Returns
    -------
    dict
        Three SHA-256 values: of the bag manifest, of the cache manifest, and of the list of per-recording
        ``X.npy`` hashes that the cache manifest holds.

    Notes
    -----
    The third value is computed from the hashes recorded by ``mmn_bags.py`` when it wrote the arrays; the arrays
    are not read again here.  ``train_v5.fingerprint`` hashes this dictionary into the entry 'data' of the
    fingerprint that every fit stores.
    """
    return {'mmn_bags_v5.csv': sha256(MANIFEST), 'cache manifest.json': sha256(CACHE / 'manifest.json'),
            'per-recording X.npy hashes': hashlib.sha256(json.dumps(
                {r['person'] + '_' + r['task']: r.get('sha256_X')
                 for r in json.loads((CACHE / 'manifest.json').read_text())['recordings']},
                sort_keys=True).encode()).hexdigest()}
