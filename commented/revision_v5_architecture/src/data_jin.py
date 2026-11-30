"""Loader of the Jin bags and of the six people-disjoint folds (paper Sec. III).

Commented edition (30 Nov 2026) of ``revision_v5_architecture/src/data_jin.py``.  The executable code is identical
to the as-run file (``as_run/revision_v5_architecture/src/data_jin.py``); only comments and docstrings differ
(``verify_same_code.py``).  Each of the 90 Jin fits stored the SHA-256 of the as-run file (345d6b12...79a7).

What the file does
------------------
It hands the Jin dataset (thought probes during a sustained-attention task, code name sart, and a visual-search
task, code name vs; Jin et al., 2019) to the training, control and evaluation code.  The probes and the EEG cache
come from the v3 stage of this project and are reused unchanged.  This loader selects the probes, cuts the 10-s
bag out of the cached 30 s, applies the segment masks and normalises each bag.  Protocol: Part J, sections J1-J4;
paper Sec. III, "Jin data" and "Splits and metric".

Where the inputs come from
--------------------------
Probes : ``revision_v3/manifests/probe_manifest_v3.csv``
    One row per probe of the behaviour logs (3,132).  It holds t0, the onset of the first probe question on the
    EEG clock; the identity unit (participant codes 26 and 27 are one unit, ``u26+27``); and the binary label:
    on task = content answers 1 and 2 (label 0), mind wandering = answers 3 and 5 (label 1).  Other answers are
    excluded.  The column ``in_binary_analysis`` marks the 2,424 labelled probes that were accepted.
    Acceptance needs at least 31.5 s of task EEG between the last questionnaire or block start and t0.  The rule
    is kept from the v2 and v3 stages for comparability; it is not label-neutral (paper Sec. III).
EEG : ``revision_v3/cache/bags_v3`` (written by ``revision_v3/src/extract_bags.py`` from the raw BDF files)
    128 scalp electrodes in microvolts; average reference over the electrodes not flagged for the probe;
    zero-phase FIR low-pass at 45 Hz (257 taps at 512 Hz); every 4th sample kept (128 Hz); the 30 s from
    t0 - 31 s to t0 - 1 s as 15 non-overlapping 2-s segments (instances) of 256 samples; linear detrend inside
    each segment.  Nothing at or after t0 - 0.5 s was read.  Each electrode is stored divided by its standard
    deviation over the 30 s (float16); that standard deviation, in microvolts, is stored next to the bag.
    Because of the acceptance rule the cached 30 s lie after the last questionnaire or block start.
Electrode flags : ``<recording>_bad.npy`` in the same cache
    One row per probe.  The flags were computed at the v2 stage from the 63.5 s before each probe, a stretch
    that holds questionnaire EEG for 603 of the analysed probes (paper Sec. III).  The extraction also flagged
    electrodes that were near-constant over the cached 30 s (standard deviation not above 1e-9 microvolts) and
    stored them as zeros.
Segment masks and exclusions : ``manifests/jin_instances_v5.csv`` (written by ``src/jin_masks.py``, label-blind)
    A probe whose window holds no task stimulus (a program stall inside a trial, which the acceptance rule does
    not catch) is excluded: 1 probe.  A segment that overlaps an artefact mark (BAD_ptp) is masked: 327 segments
    in 155 bags.  A probe without any unmasked segment is excluded: 7 probes.  This leaves 2,416 probes, 974 of
    them mind wandering, in 29 identity units.

The bag as the models see it
----------------------------
Bag
    The last ``n_inst`` = 5 segments of the cached 30 s: the 10 s from t0 - 11 s to t0 - 1 s, 128 electrodes x
    1280 samples at 128 Hz.
Normalisation (paper Sec. II; protocol J2)
    Each usable electrode is centred and scaled within its own bag with the mean and the (population) standard
    deviation of its unmasked samples.  No statistic comes from outside the bag, from masked segments or from
    other people.  Near-constant electrodes (standard deviation at or below 1e-6 in the units of the cache) are
    only centred.  Masked segments and flagged electrodes are set to zero.  Amplitude changes over time within
    the bag remain.
Segment times
    The midpoints -10, -8, -6, -4, -2 s relative to t0, the same for every probe.  They are the t_i of the
    phase in paper Eq. (5).  They are positions inside the bag; they hold no block, session or clock time.
Independent unit
    The identity unit (29).  All recordings of a unit fall into the same part of a fold.
Cell of the usual AUROC (paper Eq. 11)
    One unit's task, pooled over sessions: identity unit x task.

Outputs
-------
None on disk.  ``load`` returns a dictionary of arrays, ``folds`` the six folds, ``split_index`` the bag indices of
a fold, ``fingerprint`` the hashes of the inputs.

How it is used
--------------
The file is imported, not run: ``train_v5.py`` (``load_dataset('jin', ...)``), ``controls_v5.py``,
``evaluate_v5.py``, ``jin_masks.py`` (for the path of the manifests), preflight and post-hoc scripts, and
``make_run_matrix_jin.py``, which called ``load`` and ``folds`` to freeze the folds in ``RUN_MATRIX_JIN.json``.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

V5 = Path(__file__).resolve().parents[1]                   # .../revision_v5_architecture
V3 = V5.parent / 'revision_v3'                             # the v3 stage of this project, next to this folder
BAGS, MANIFESTS = V3 / 'cache' / 'bags_v3', V3 / 'manifests'
# 128 electrodes; 128 Hz; 256 samples per 2-s segment; 15 segments (30 s) per cached bag
CHANNELS, SFREQ, INST, CACHED_INST = 128, 128.0, 256, 15


def instance_time(n_inst):
    """Midpoint of every 2-s segment in seconds relative to t0, the onset of the first probe question.

    Parameters
    ----------
    n_inst : int
        Number of segments in the bag.

    Returns
    -------
    float32 array (n_inst,)
        For ``n_inst`` = 5: -10, -8, -6, -4, -2.

    Notes
    -----
    The bag ends 1 s before t0 and holds ``n_inst`` segments of 2 s, so it starts at -1 - 2 n_inst seconds.
    Segment k starts 2k seconds later, and its midpoint lies 1 s after its start.
    """
    return (-1.0 - 2.0 * n_inst + 2.0 * np.arange(n_inst) + 1.0).astype(np.float32)


def sha256(path):
    """SHA-256 of a file as a hexadecimal string; the file is read in blocks of 1 MiB."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# Label-blind segment masks and exclusions, one row per probe of the v3-stage binary analysis (src/jin_masks.py)
V5_INSTANCES = V5 / 'manifests' / 'jin_instances_v5.csv'


def load(n_inst=5, with_eeg=True, apply_v5_checks=True):
    """Load the probes of the binary analysis in the order of the probe manifest.

    Parameters
    ----------
    n_inst : int
        Number of 2-s segments per bag, counted back from the end of the cached 30 s (1 to 15).  The study uses
        5 (``RUN_MATRIX_JIN.json``, "input").
    with_eeg : bool
        False skips the EEG (``X`` is None).  ``evaluate_v5.py``, ``make_run_matrix_jin.py``,
        ``posthoc_jin_controls_v5.py`` and ``jin_balanced_coverage_v5.py`` load the dataset this way: they use the
        labels and the other tables, not the EEG.
    apply_v5_checks : bool
        True (the study): drop the probes excluded by ``jin_masks.py`` and use its segment masks; this needs
        ``n_inst`` = 5.  False gives the 2,424 probes of the v3 stage with no segment masked; only
        ``jin_balanced_coverage_v5.py`` uses it, to compare the two probe sets.

    Returns
    -------
    dict
        With n = 2,416 probes, E = 128 electrodes, N = ``n_inst`` segments and L = 256 samples per segment:

        name : str
            'jin'.
        X : float16 array (n, E, N * L) or None
            Normalised EEG, dimensionless.  The time axis runs over the whole bag (1280 samples at 128 Hz);
            ``train_v5.batch`` reshapes it to (bags, N, E, L).  Masked segments and flagged electrodes are zero.
        bad : bool array (n, E)
            True for electrodes flagged for the probe (the complement of kappa_e in the paper).
        instance_ok : bool array (n, N)
            True for unmasked segments (m_i in the paper).
        time : float32 array (N,)
            Segment midpoints in seconds relative to t0.
        n_inst, sfreq, channels : int, float, int
            ``n_inst``, 128.0 Hz, 128.
        y : float32 array (n,)
            Label: 1 = mind wandering, 0 = on task.
        unit, identity : object arrays (n,)
            Identity unit, the independent unit of the folds, the loss weights and the resampling.  The two
            fields are equal.
        task : object array (n,)
            'sart' or 'vs'.
        cell : object array (n,)
            'identity unit/task', the cell of the usual AUROC.
        recording, session : arrays (n,)
            Recording (for example 'sub1_1') and session number.
        block, pos : arrays (n,)
            'recording/block number' and the position of the probe in its block.  The mirror-balanced score W
            compares probes of one block at different positions.
        samepos, slot_block : arrays (n,)
            'identity unit/task/position in block' and a code of the block.  The mirror-balanced score X
            compares probes at one position in different blocks.
        item, manifest_row : int arrays (n,)
            Row of the probe in the v3 probe manifest, the key that joins predictions to probes.  The two
            fields are equal.
        n_bad : int array (n,)
            Number of flagged electrodes of the probe.
        n_valid : int array (n,)
            Number of unmasked segments of the probe.
        table : pandas.DataFrame
            The rows of the probe manifest that were loaded.

    Notes
    -----
    The cached values are already divided by the electrode's standard deviation over the 30 s.  The loader
    centres and scales again inside the 10-s bag, so the statistics of the bag itself decide the final scale.

    The fields ``block``, ``pos``, ``samepos`` and ``slot_block`` serve the mirror-balanced scores W, X and
    T = 0.556 W + 0.444 X of the Jin protocol (paper Sec. III).  These scores cancel only clock effects that are
    additive in block and position.
    """
    assert 1 <= n_inst <= CACHED_INST
    man = pd.read_csv(MANIFESTS / 'probe_manifest_v3.csv')         # every probe of the behaviour logs: 3,132 rows
    use = man[man.in_binary_analysis].reset_index(drop=True)       # accepted probes with a binary label: 2,424
    inst_ok = np.ones((len(use), n_inst), bool)                    # (probes, segments); True = unmasked
    if apply_v5_checks:
        # the masks were built for the five segments of [t0 - 11, t0 - 1] s and have no meaning for another bag
        assert n_inst == 5, 'the v5 instance masks are defined for the 10-s bag'
        # align the mask table with the probes through the manifest row; a probe without a row would give NaN
        chk = pd.read_csv(V5_INSTANCES).set_index('manifest_row').reindex(use.row)
        assert chk.index.notna().all() and chk.recording.notna().all(), 'instance table does not cover every probe'
        keep = chk.included.to_numpy(bool)                         # False for the 1 + 7 excluded probes
        inst_ok = chk[[f'inst{k}_ok' for k in range(5)]].to_numpy(bool)[keep]      # (2416, 5)
        use = use[keep].reset_index(drop=True)                     # 2,416 probes; the index is the bag position
    n = len(use)
    # (bags, electrodes, samples of the whole bag) = (2416, 128, 1280) for n_inst = 5; float16
    X = np.empty((n, CHANNELS, n_inst * INST), np.float16) if with_eeg else None
    bad = np.empty((n, CHANNELS), bool)                            # (bags, electrodes)
    # one cache file per recording; sort=False keeps the order of the manifest
    for file, g in use.groupby('bag_file', sort=False):
        rows = g.bag_row.to_numpy()                                # rows of these probes inside the cache file
        at = g.index.to_numpy()                                    # their positions in the output
        bad[at] = np.load(BAGS / file.replace('_X.npy', '_bad.npy'))[rows]         # flags per probe: (probes, 128)
        if with_eeg:
            # the cached bag is (probes, 128, 3840) and ends at t0 - 1 s.  Its last n_inst * 256 samples are the
            # bag of this study: (probes, 128, 1280) = [t0 - 11, t0 - 1] s.  float32 for the statistics.
            x = np.asarray(np.load(BAGS / file, mmap_mode='r')[rows][:, :, -n_inst * INST:], np.float32)
            # every sample inherits the mask of its segment: (bags, N) -> (bags, N * 256) -> (bags, 1, samples)
            ok = np.repeat(inst_ok[at], INST, axis=1)[:, None, :]                  # True = unmasked sample
            cnt = ok.sum(axis=2, keepdims=True)                    # unmasked samples per bag: (bags, 1, 1)
            # mean and population standard deviation (divisor cnt) of each electrode over its unmasked samples
            # only: (bags, 128, 1).  Masked samples enter neither statistic.
            mu = (x * ok).sum(axis=2, keepdims=True) / cnt
            sd = np.sqrt((((x - mu) * ok) ** 2).sum(axis=2, keepdims=True) / cnt)
            # centre and scale.  An electrode with sd <= 1e-6 is only centred (division by 1), which avoids a
            # division by zero.  Masked samples are set to zero.  The result is cast to float16 on assignment.
            X[at] = np.where(ok, (x - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0)
    if with_eeg:
        # flagged electrodes carry zeros in every segment; the mask (n, E) selects whole electrode rows.  The
        # PatchMIL encoder also excludes them through ``bad``: as attention keys and in the pooling over
        # electrodes.
        X[bad] = 0
    # index of the recording within its identity unit, in the order of the manifest (0, 1, ...).  Most units have
    # two recordings; u26+27 has four.
    recno = use.groupby('identity_unit').recording.transform(lambda s: pd.factorize(s)[0]).to_numpy()
    return dict(
        name='jin', X=X, bad=bad, instance_ok=inst_ok, time=instance_time(n_inst), n_inst=n_inst,
        sfreq=SFREQ, channels=CHANNELS,
        y=use.label.to_numpy(np.float32),                          # 1 = mind wandering, 0 = on task
        unit=use.identity_unit.to_numpy(),                         # the identity unit is the independent unit
        identity=use.identity_unit.to_numpy(), task=use.task.to_numpy(),
        cell=(use.identity_unit + '/' + use.task).to_numpy(),      # cell of the usual AUROC: one unit's task
        recording=use.recording.to_numpy(), session=use.session.to_numpy(),
        # fields of the mirror-balanced scores.  W: probes of one block (block) at different positions (pos).
        block=(use.recording + '/' + use.block_number.astype(str)).to_numpy(),
        pos=use.position_in_block.to_numpy(),
        # X: probes at one position of one unit and task (samepos) in different blocks (slot_block)
        samepos=(use.identity_unit + '/' + use.task + '/' + use.position_in_block.astype(str)).to_numpy(),
        # block code: tens = recording of the unit (1, 2, ...), ones = rank of the block within its task
        slot_block=(recno + 1) * 10 + use.block_rank_in_task.to_numpy(),
        item=use.row.to_numpy(), manifest_row=use.row.to_numpy(),  # row in the v3 probe manifest
        n_bad=bad.sum(axis=1), n_valid=inst_ok.sum(axis=1), table=use)


def folds(units, k=6, seed=20261116):
    """Six people-disjoint folds, drawn without any use of labels or scores.

    The sorted identity units are shuffled once with a seeded generator and cut into ``k`` parts.  Fold f is
    assessed on part f, selects its epoch (paper Eq. 10) on part (f + 1) mod k and is trained on the other
    k - 2 parts.  Every unit is therefore assessed in exactly one fold.

    Parameters
    ----------
    units : array-like of str
        The identity unit of every probe; only the set of names is used.
    k : int
        Number of parts (6; protocol J4).
    seed : int
        Seed of ``numpy.random.default_rng`` (20261116; protocol J4 and ``fold_seed`` of
        ``RUN_MATRIX_JIN.json``).  Generator and seed are those of the v3 stage, so the folds are the same.

    Returns
    -------
    list of dict
        One dictionary per fold with the keys 'split' ('fold0' ... 'fold5') and 'assessment', 'validation',
        'train' (sorted lists of identity units).

    Notes
    -----
    With 29 units ``numpy.array_split`` gives parts of 5, 5, 5, 5, 5 and 4 units.  The resulting lists are frozen
    in ``RUN_MATRIX_JIN.json``; ``train_v5.load_dataset`` stops if this function returns anything else.
    """
    u = np.array(sorted(set(units)))                       # sorted first, so the order of the probes has no effect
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
        of ``ds``, in ascending order.  A bag belongs to a part when its identity unit is in the part's list.
    """
    idx = {k: np.flatnonzero(np.isin(ds['unit'], split[k])) for k in ('train', 'validation', 'assessment')}
    # no identity unit may appear in two parts: otherwise a score on "unseen people" would not be one
    assert not (set(split['train']) & set(split['validation'])) \
        and not (set(split['train']) & set(split['assessment'])) \
        and not (set(split['validation']) & set(split['assessment'])), 'identity leak between parts'
    return idx


def fingerprint():
    """Hashes of the inputs this loader reads.

    Returns
    -------
    dict
        Four entries: the SHA-256 of the probe manifest, of the cache manifest and of the table of segment masks
        (None if that table does not exist), and a SHA-256 of the list of per-recording ``X.npy`` hashes that
        the cache manifest holds.

    Notes
    -----
    The last value is computed from the hashes recorded by the v3-stage extraction when it wrote the arrays; the
    arrays are not read again here.  ``train_v5.fingerprint`` hashes this dictionary into the entry 'data' of the
    fingerprint that every fit stores.
    """
    out = {'probe_manifest_v3.csv': sha256(MANIFESTS / 'probe_manifest_v3.csv'),
           'bags_v3/manifest.json': sha256(BAGS / 'manifest.json'),
           'jin_instances_v5.csv': sha256(V5_INSTANCES) if V5_INSTANCES.exists() else None}
    cache = json.loads((BAGS / 'manifest.json').read_text())
    out['bags_v3 per-recording X.npy hashes (from its manifest)'] = hashlib.sha256(
        json.dumps({r['recording']: r.get('sha256', {}).get('X.npy') for r in cache['recordings']},
                   sort_keys=True).encode()).hexdigest()
    return out
