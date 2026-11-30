"""Builds the auditory bags from the raw recordings: triggers, labels, exclusions and signal path (paper Sec. III).

Commented edition (30 Nov 2026) of ``revision_v5_architecture/src/mmn_bags.py``.  The executable code is identical
to the as-run file (``as_run/revision_v5_architecture/src/mmn_bags.py``); only comments and docstrings differ
(``verify_same_code.py``).

This script wrote the cache that ``data_mmn.py`` loads for the 90 auditory fits.  It implements the paragraphs
"Signal path" and "Auditory data" of paper Sec. III and Part M1 of the protocol, which was fixed before any
assessment in this study.  The task is auditory change versus repetition.  Labels and exclusions come from the
trigger channel only; no EEG sample enters them.

Data
----
Auditory dataset (code name mmn): BioSemi recordings at 1024 Hz with 64 scalp electrodes, 8 external channels
(not used) and the Status channel, which carries the triggers.  Used are the recordings ``as``, ``ac`` and ``ascr``
(run 001) of the 22 participants sub-01 ... sub-22: 65 recordings of about 11.4 min (sub-15 has no ``as``).

Stimuli and trigger codes
-------------------------
When this script was written the paradigm had been inferred from the triggers.  The stimulus files of the
experiment were found afterwards (post hoc; protocol, Addendum 6).  They confirm the paradigm and correct two
names that the code still uses (marked below).

* Three roving conditions, one recording each: 300-ms pure tones (``as``), natural sounds (``ac``) and scrambled
  natural sounds (``ascr``).  A train repeats one sound 2 to 12 times, one stimulus per 1.003 s.  All participants
  hear the same sequence in a condition.
* Codes 1 ... 12: the position of a stimulus in its train.  Code 1 is the first stimulus of a train, that is, the
  first stimulus after a change of sound.
* Codes 100 + position: a trial at that position at which the fixation cross changes its orientation; the
  participant answers with a key press (code 15).  The sound of such a trial is not different.  The code calls
  these trials "catch" (variable ``catch``, exclusion text 'catch stimulus in the sequence'); they are
  fixation-cross flips, not auditory catch trials (Addendum 6).
* Codes 201 ... 220: a practice train of 20 trials before the sequence.  The exclusion text of the code calls it
  "lead-in".  Code 254 marks the start.
* The trigger precedes the sound: the sound starts about 0.10 s after the trigger (measured in a latency-test
  recording; Addendum 6).  Every time t in this file is a trigger time.
* The recordings hold 42,900 stimuli (65 x 660).  This script reads 42,914 trigger events with stimulus codes
  (field ``n_stimuli`` of the cache manifest): fourteen are a second value held for 1-2 samples on a trigger
  pulse.  No bag or label is affected; read as one event per pulse, the rule would have given 6 more bags
  (Addendum 7).

Bag and labels
--------------
A bag is the 10 s [t - 8, t + 2) s around a target trigger at t: five 2-s segments (instances), and the target
starts the last one.  The code says "run" for a train and "repeat" for an established repetition.

change (label 1)
    The target has position 1 and the train before it had exactly nine stimuli.
established repetition (label 0)
    The target has position 10 in a train of at least eleven stimuli.

In both classes the nine stimuli before the target are positions 1 to 9 of one train, so the eight stimuli before
the target are positions 2 to 9, and the first stimulus of that train lies nine stimuli (about 9.03 s) before the
target, outside the bag.  The classes differ in the target and in the stimulus after it (position 2 after a
change, position 11 after an established repetition).  The triggers do not code which sound was played.  The
sequence files show (post hoc; Addendum 6, paper Sec. III) that the sounds are not matched between the classes:
each class is tied to particular trains, and within a condition the classes share at most 2 pre-target and 2
target sounds.

Exclusions (number of targets; protocol M1, paper Sec. III)
-----------------------------------------------------------
Of the 2,201 targets (905 changes) the script drops, in this order:

1. 606 with a fixation-cross flip among the eleven stimuli from the start of the train to the stimulus after the
   target;
2. 2 with an onset interval outside [0.99, 1.02] s among those eleven stimuli;
3. 33 with any other trigger code (key press, practice stimulus, start code) inside the read window
   (t - 8.5, t + 2.5) s;
4. 0 with a read window that leaves the recording;
5. 64 established repetitions whose bag overlaps a kept change bag of the same recording.

This leaves 1,496 bags: 639 changes and 857 established repetitions, 15 to 29 per recording.  Only the first
reason that applies is stored.

Rule 5 tests an established repetition against changes only.  Two change bags can also overlap: when a train of
exactly nine stimuli follows another train of exactly nine, the two change targets are 9.03 s apart and their
bags share about 0.97 s.  The code keeps both; ``manifests/mmn_bags_v5.csv`` holds 106 such pairs.  The two bags of
a pair come from one recording, so they always fall into the same part of a fold.

Signal path (paper Sec. III, "Signal path"; protocol M1)
--------------------------------------------------------
1. The 64 scalp electrodes in microvolts.
2. Electrode flags, once per recording and without labels: |robust z| > 4 of the log median absolute first
   difference over the whole recording (``channel_flags``).  Two electrodes of one recording are flagged.
3. Per bag, the 11 s [t - 8.5, t + 2.5) s are read: the bag and a margin of 0.5 s on either side.
4. Average reference over the unflagged electrodes; then the mean of each electrode over the 11 s is removed.
5. Zero-phase FIR low-pass at 45 Hz (513 taps at 1024 Hz, Hamming window), applied inside the 11 s only.
6. The margins are cut off and every 8th sample is kept: 128 Hz, 1280 samples.
7. Linear detrend inside each 2-s segment.
8. Normalisation (paper Sec. II): each usable electrode is centred and scaled within its own bag with the mean
   and the (population) standard deviation of its samples.  The dataset has no masked segments, because the raw
   recordings carry no artefact annotations, so these are all 1280 samples.  Flagged electrodes are set to zero.
   An electrode with a standard deviation at or below 1e-9 microvolts is centred, not scaled, and set to zero;
   no bag of the cache has such an electrode.  Amplitude changes over time within the bag remain.

The signal path follows that of the Jin cache (``revision_v3/src/extract_bags.py``).  Here the flags are per
recording, not per probe; the filter has 513 taps at 1024 Hz instead of 257 at 512 Hz, the same length in
seconds; and the bag is normalised in this script, whereas the Jin loader normalises its 10-s bag itself.

Outputs
-------
``cache/mmn_bags_v5/<person>_<task>_X.npy``
    float16, (bags of the recording, 64, 1280): the normalised bags.
``cache/mmn_bags_v5/<person>_<task>_scale_uV.npy``
    float32, (bags, 64): the standard deviation in microvolts by which each electrode was divided.
``cache/mmn_bags_v5/<person>_<task>_bad.npy``
    bool, (64,): the electrode flags of the recording.
``cache/mmn_bags_v5/<person>_<task>_bags.csv`` and ``..._candidates.csv``
    The kept bags, and every target with the reason for its exclusion.
``cache/mmn_bags_v5/manifest.json``
    Parameters and one record per recording (counts, trigger codes, flagged electrodes, SHA-256 of ``X.npy``).
``manifests/mmn_bags_v5.csv``
    All kept bags with a running ``bag_id``; this is the table that ``data_mmn.load`` reads.

How to run
----------
``python src/mmn_bags.py [workers]`` (3 worker processes by default).  It reads the raw recordings from the path
``MMN`` below and overwrites the outputs.  A new run writes a new ``manifest.json`` (it holds the creation time and
the run times), so the hash of that file, which enters the data fingerprint stored by every auditory fit,
changes even if all arrays are equal.  Other scripts import this module for its constants and functions
(``controls_v5.py``, ``preflight_mmn.py``, ``posthoc_mmn_erp.py``, ``posthoc_mmn_prestim_v5.py``); importing it
builds no bag and writes no file.
"""
import hashlib
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal

V5 = Path(__file__).resolve().parents[1]                   # .../revision_v5_architecture
# raw recordings, one folder per participant (absolute path on the computer that ran the study)
MMN = Path('/media/shailendra-yadav/DATA1/IIT Roorkee/IIT Roorkee/Dataset/MMN Data')
OUT = V5 / 'cache' / 'mmn_bags_v5'
TASKS = ('as', 'ac', 'ascr')                               # the three auditory recording types, in output order
SF_IN, DECIM = 1024.0, 8                                   # rate of the recordings (Hz); 1024 / 8 = 128 Hz
PRE, POST, MARGIN = 8.0, 2.0, 0.5                          # seconds: bag before / after the target; filter margin
N_INST, INST = 5, 256                                      # segments per bag; samples per 2-s segment at 128 Hz
# Low-pass filter: 513 taps, cut-off 45 Hz, Hamming window, designed for 1024 Hz.  The taps are symmetric about
# the centre tap, so a centred convolution delays nothing (zero phase).  The filter reaches 256 samples = 0.25 s
# to either side, half of MARGIN.
FIR = signal.firwin(513, 45.0, fs=SF_IN, window='hamming')
# Labels of the 64 scalp electrodes in the order of the files.  A recording with another order builds no bag:
# the assertion in ``one`` fails and the recording is recorded as FAILED.
BIOSEMI64 = ['Fp1', 'AF7', 'AF3', 'F1', 'F3', 'F5', 'F7', 'FT7', 'FC5', 'FC3', 'FC1', 'C1', 'C3', 'C5', 'T7',
             'TP7', 'CP5', 'CP3', 'CP1', 'P1', 'P3', 'P5', 'P7', 'P9', 'PO7', 'PO3', 'O1', 'Iz', 'Oz', 'POz', 'Pz',
             'CPz', 'Fpz', 'Fp2', 'AF8', 'AF4', 'AFz', 'Fz', 'F2', 'F4', 'F6', 'F8', 'FT8', 'FC6', 'FC4', 'FC2',
             'FCz', 'Cz', 'C2', 'C4', 'C6', 'T8', 'TP8', 'CP6', 'CP4', 'CP2', 'P2', 'P4', 'P6', 'P8', 'P10', 'PO8',
             'PO4', 'O2']


def recordings():
    """List the auditory recordings of sub-01 ... sub-22.

    Returns
    -------
    list of dict
        One entry per recording with the keys 'person' ('sub-01' ...), 'task' ('as', 'ac' or 'ascr') and 'path',
        ordered by participant and then as in ``TASKS``.

    Notes
    -----
    A recording that does not exist is skipped (sub-15 has no ``as``), which gives 65 recordings.  Two files for
    one participant and recording type stop the script, so that none is chosen silently.
    """
    out = []
    for k in range(1, 23):                                 # sub-01 ... sub-22
        folder = MMN / f'sub-{k:02d}'
        for task in TASKS:
            hits = sorted(folder.glob(f'*_task-{task}_run-001.bdf'))
            if len(hits) == 1:
                out.append(dict(person=f'sub-{k:02d}', task=task, path=str(hits[0])))
            elif len(hits) > 1:
                raise RuntimeError(f'ambiguous files for {folder.name} {task}: {hits}')
    return out


def stimulus_table(raw):
    """Decode the Status channel into a table of stimuli and a table of all other trigger events.

    Parameters
    ----------
    raw : mne.io.Raw
        One recording, opened without loading the EEG.

    Returns
    -------
    s : pandas.DataFrame
        One row per trigger event with a stimulus code, in time order.  Columns: ``t`` (seconds from the start
        of the recording), ``code``, ``catch`` (True for codes above 100: a trial with a fixation-cross flip) and
        ``pos`` (position of the stimulus in its train, 1 ... 12).
    other : pandas.DataFrame
        ``t`` and ``code`` of every other event: key presses (15), the practice train (201 ... 220) and the start
        code (254).
    """
    # mask 0xFFFF keeps the low 16 bits of the Status word, where the trigger codes are.  consecutive=True
    # starts a new event at every change to a non-zero value, also from another non-zero value; shortest_event=1
    # accepts values held for one sample; initial_event=True also takes a value present at the first sample.
    # With these settings a second value held for 1-2 samples on a trigger pulse is read as an event of its own.
    ev = mne.find_events(raw, stim_channel='Status', shortest_event=1, mask=0xFFFF, mask_type='and',
                         consecutive=True, initial_event=True, verbose='ERROR')
    t = ev[:, 0] / raw.info['sfreq']                       # sample index -> seconds from the recording's start
    code = ev[:, 2]                                        # the value the Status channel changed to
    # stimulus codes: 1-12 (position in the train) and 101-112 (the same with a fixation-cross flip)
    stim = (code >= 1) & (code <= 12) | (code >= 101) & (code <= 112)
    s = pd.DataFrame(dict(t=t[stim], code=code[stim]))
    s['catch'] = s.code > 100                              # trial with a fixation-cross flip
    s['pos'] = np.where(s.catch, s.code - 100, s.code)     # position in the train, with or without a flip
    other = pd.DataFrame(dict(t=t[~stim], code=code[~stim]))
    return s.reset_index(drop=True), other


def candidates(s, other, duration):
    """Find every change target and every established-repetition target, and why a target is excluded.

    Parameters
    ----------
    s : pandas.DataFrame
        Stimulus table of one recording (``stimulus_table``).
    other : pandas.DataFrame
        The other trigger events of the recording (``stimulus_table``).
    duration : float
        Length of the recording in seconds.

    Returns
    -------
    pandas.DataFrame
        One row per target with the columns ``stim_index`` (row of the target in ``s``), ``t`` (trigger time of the
        target in seconds), ``label`` (1 = change, 0 = established repetition), ``next_pos`` (position code of the
        stimulus after the target) and ``reason`` ('' if the target is kept, otherwise the first exclusion that
        applies).

    Notes
    -----
    A target needs nine stimuli before it and one after it.  In both classes the nine stimuli before the target
    must be positions 1 to 9 of one train.  The classes therefore have the same position structure before the
    target; they do not have the same sounds (see the module docstring).

    At the nominal interval of 1.003 s the triggers of the seven stimuli before the target (positions 3 to 9)
    and of the stimulus after it lie inside the bag [t - 8, t + 2) s.  The trigger of position 2 lies 8.02 s
    before the target, about 0.02 s before the bag starts; its sound, about 0.10 s after the trigger, starts
    inside the bag.

    The exclusions use trigger codes and trigger times only.  They do not depend on the label, except for the
    last one, which removes established repetitions in favour of changes.  That rule does not test two changes
    against each other (see "Exclusions" in the module docstring).
    """
    pos, catch, t = s.pos.to_numpy(), s.catch.to_numpy(), s.t.to_numpy()   # one entry per stimulus
    rows = []
    for i in range(9, len(s) - 1):                                              # i: index of a possible target
        ctx = pos[i - 9:i]                                                      # the 9 stimuli before the target
        if pos[i] == 1 and np.array_equal(ctx, np.arange(1, 10)):
            label = 1           # change: a new train starts at i; the train before it had exactly 9 stimuli
        elif pos[i] == 10 and np.array_equal(ctx, np.arange(1, 10)) and pos[i + 1] == 11:
            label = 0           # established repetition: 10th stimulus of a train that goes on to at least 11
        else:
            continue
        reason = ''
        seq = slice(i - 9, i + 2)       # 11 stimuli: from the start of the train to the one after the target
        if catch[seq].any():            # a trial with a fixation-cross flip among them
            reason = 'catch stimulus in the sequence'
        ioi = np.diff(t[seq])           # the 10 onset intervals among these stimuli, in seconds (nominal 1.003)
        if not reason and (ioi.min() < 0.99 or ioi.max() > 1.02):
            reason = 'irregular onset interval'
        lo, hi = t[i] - PRE - MARGIN, t[i] + POST + MARGIN      # the read window: t - 8.5 s and t + 2.5 s
        # any event that is not a stimulus (key press, practice train, start code) strictly inside the read window
        if not reason and ((other.t > lo) & (other.t < hi)).any():
            reason = 'response or lead-in code in the window'
        if not reason and (lo < 0 or hi > duration):            # the 11 s must lie inside the recording
            reason = 'window outside the recording'
        rows.append(dict(stim_index=i, t=t[i], label=label, next_pos=int(pos[i + 1]), reason=reason))
    c = pd.DataFrame(rows)
    if len(c):
        # A kept established repetition whose bag [t - 8, t + 2) s overlaps the bag of a kept change is
        # excluded.  This happens when the train that the change starts has at least 11 stimuli: its 10th
        # stimulus is 9.03 s after the change, so that bag would start about 1 s before the change bag ends.
        # Only repetitions are tested against changes; two kept changes are not tested against each other.
        ch = c[(c.label == 1) & (c.reason == '')]
        for j in c.index[(c.label == 0) & (c.reason == '')]:
            if ((c.loc[j, 't'] - PRE < ch.t + POST) & (c.loc[j, 't'] + POST > ch.t - PRE)).any():
                c.loc[j, 'reason'] = 'overlaps a change bag'
    return c


def channel_flags(x):
    """Flag electrodes whose sample-to-sample activity is far from that of the other electrodes.

    Parameters
    ----------
    x : array (electrodes, samples)
        The whole recording in microvolts at 1024 Hz, before re-referencing and filtering.

    Returns
    -------
    bool array (electrodes,)
        True for a flagged electrode.

    Notes
    -----
    The measure of an electrode is the base-10 logarithm of its median absolute first difference (microvolts per
    sample); a constant offset of the electrode does not change it.  The measure is compared across the
    electrodes of the recording with a robust z-score: distance from the median in units of 1.4826 times the
    median absolute deviation.  An electrode is flagged when |z| > 4, in either direction.  The flags use the
    whole recording and no trigger, so they are label-blind.  The constants 1e-30 and 1e-12 only prevent a
    logarithm of zero and a division by zero.
    """
    amp = np.log10(np.median(np.abs(np.diff(x, axis=1)), axis=1) + 1e-30)      # (electrodes,)
    med = np.median(amp)
    z = (amp - med) / (1.4826 * np.median(np.abs(amp - med)) + 1e-12)
    return np.abs(z) > 4


def one(rec):
    """Build and store the bags of one recording.

    Parameters
    ----------
    rec : dict
        One entry of ``recordings()``: 'person', 'task', 'path'.

    Returns
    -------
    dict
        The record of this recording for ``manifest.json``: status 'ok' with the counts, the trigger codes, the
        flagged electrodes and the SHA-256 of ``X.npy``; or status 'FAILED' with the error text.

    Notes
    -----
    Writes the five files ``<person>_<task>_{X.npy, scale_uV.npy, bad.npy, bags.csv, candidates.csv}`` into
    ``OUT``.  The steps of the signal path are numbered as in the module docstring.  All 65 recordings of the
    study returned 'ok'.
    """
    t0 = time.time()                                       # wall-clock start, for the run time in the record
    try:
        raw = mne.io.read_raw_bdf(rec['path'], preload=False, verbose='ERROR')
        sf = float(raw.info['sfreq'])
        assert sf == SF_IN, sf                             # the filter and all sample counts assume 1024 Hz
        names = raw.ch_names[:64]
        assert names == BIOSEMI64, f'channel order differs: {names[:5]}'
        dur = raw.n_times / sf                             # length of the recording in seconds
        s, other = stimulus_table(raw)
        cand = candidates(s, other, dur)
        # (1) the 64 scalp electrodes of the whole recording, (64, samples); MNE returns volts -> microvolts
        x_all = raw.get_data(picks=np.arange(64)) * 1e6
        bad = channel_flags(x_all)                         # (2) flags of the recording: (64,)
        keep = cand[cand.reason == ''].reset_index(drop=True)      # the bags of this recording, in time order
        X, scale = [], []
        n_read = int(round((PRE + POST + 2 * MARGIN) * sf))        # read window: 11 s = 11264 samples
        m0 = int(round(MARGIN * sf))                               # margin: 0.5 s = 512 samples
        for _, r in keep.iterrows():
            start = int(round((r.t - PRE - MARGIN) * sf))          # (3) first sample of the read window, t - 8.5 s
            x = x_all[:, start:start + n_read].copy()              # (64, 11264)
            # (4) average reference: the mean over the unflagged electrodes at each sample is subtracted from
            # all 64 electrodes, so flagged electrodes do not enter the reference
            x -= x[~bad].mean(axis=0, keepdims=True)
            x -= x.mean(axis=1, keepdims=True)                     # mean of each electrode over the 11 s removed
            # (5) centred convolution with the symmetric filter = zero-phase low-pass.  mode='same' treats the
            # signal as zero outside the 11 s; the filter reaches 0.25 s, so this affects only the margins.
            x = signal.fftconvolve(x, FIR[None, :], mode='same', axes=1)       # (64, 11264)
            # (6) cut off the margins and keep every 8th sample: (64, 1280) at 128 Hz.  Sample j lies at
            # t - 8 + j / 128 s, so the target trigger is sample 1024, the first sample of the last segment.
            x = x[:, m0:m0 + int(round((PRE + POST) * sf)):DECIM]
            assert x.shape[1] == N_INST * INST, x.shape
            # (7) linear detrend inside each segment: (64, 1280) -> (64, 5, 256) -> detrend -> (64, 1280)
            x = signal.detrend(x.reshape(64, N_INST, INST), axis=2, type='linear').reshape(64, -1)
            # (8) centre and scale each electrode within the bag.  sd: population standard deviation over the
            # 1280 samples, in microvolts, (64,)
            sd = x.std(axis=1)
            flat = ~(sd > 1e-9)                                    # near-constant electrode: not scaled
            x = (x - x.mean(axis=1, keepdims=True)) / np.where(flat, 1.0, sd)[:, None]
            x[bad | flat] = 0.0                                    # flagged and near-constant electrodes are zero
            X.append(x.astype(np.float16))
            scale.append(sd.astype(np.float32))                    # standard deviation in microvolts, kept on file
        stem = f"{rec['person']}_{rec['task']}"
        X = np.stack(X) if X else np.zeros((0, 64, N_INST * INST), np.float16)     # (bags, 64, 1280)
        np.save(OUT / f'{stem}_X.npy', X)
        np.save(OUT / f'{stem}_scale_uV.npy', np.stack(scale) if scale else np.zeros((0, 64), np.float32))
        np.save(OUT / f'{stem}_bad.npy', bad)
        # bag_row: row of the bag in this recording's X.npy; the loader addresses the bags with it
        keep.assign(person=rec['person'], task=rec['task'], bag_row=np.arange(len(keep))).to_csv(
            OUT / f'{stem}_bags.csv', index=False)
        cand.assign(person=rec['person'], task=rec['task']).to_csv(OUT / f'{stem}_candidates.csv', index=False)
        codes = pd.concat([s.code, other.code]).value_counts().sort_index()    # how often each trigger code occurs
        return dict(
            person=rec['person'], task=rec['task'], file=Path(rec['path']).name, status='ok',
            duration_s=round(dur, 1),
            n_stimuli=int(len(s)),                         # trigger events with a stimulus code
            n_catch=int(s.catch.sum()),                    # stimuli with a fixation-cross flip
            n_changes=int((s.pos == 1).sum() - 0),         # stimuli at position 1, that is, starts of trains
            codes={int(k): int(v) for k, v in codes.items()},
            ioi_median_s=float(np.median(np.diff(s.t))),   # median onset interval in seconds
            candidates_change=int((cand.label == 1).sum()) if len(cand) else 0,
            candidates_repeat=int((cand.label == 0).sum()) if len(cand) else 0,
            kept_change=int((keep.label == 1).sum()), kept_repeat=int((keep.label == 0).sum()),
            excluded=({k: int(v) for k, v in cand[cand.reason != ''].reason.value_counts().items()}
                      if len(cand) else {}),
            flagged_channels=[names[j] for j in np.flatnonzero(bad)], seconds=round(time.time() - t0, 1),
            sha256_X=hashlib.sha256((OUT / f'{stem}_X.npy').read_bytes()).hexdigest())
    except Exception as exc:                                                    # recorded, never dropped silently
        return dict(person=rec['person'], task=rec['task'], status='FAILED', error=f'{type(exc).__name__}: {exc}',
                    seconds=round(time.time() - t0, 1))


def main():
    """Build the bags of all recordings and write the two manifests.

    The optional command-line argument is the number of worker processes (default 3); one worker handles one
    recording at a time.
    """
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    OUT.mkdir(parents=True, exist_ok=True)
    recs = recordings()
    print(f'{len(recs)} auditory recordings', flush=True)
    res = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(one, recs):           # results arrive in the order in which they finish
            res.append(r)
            print(r['person'], r['task'], r['status'], r.get('kept_change'), r.get('kept_repeat'),
                  r.get('excluded', r.get('error')), f"{r['seconds']} s", flush=True)
    # fixed order (participant, then as, ac, ascr), so the bag ids do not depend on which worker finished first
    res = sorted(res, key=lambda r: (r['person'], TASKS.index(r['task'])))
    man = dict(version='mmn_bags_v5', created=time.strftime('%Y-%m-%d %H:%M:%S'), source=str(MMN),
               parameters=dict(bag_s=[-PRE, POST], instances=N_INST, samples_per_instance=INST,
                               sfreq_out=SF_IN / DECIM, fir='firwin(513, 45 Hz, hamming) zero-phase',
                               reference='average of unflagged channels', detrend='linear per instance',
                               normalisation='channel-wise z-score over the bag',
                               flags='robust z > 4 of log median |first difference| per recording',
                               dtype='float16'),
               recordings=res)
    (OUT / 'manifest.json').write_text(json.dumps(man, indent=1))
    ok = [r for r in res if r['status'] == 'ok']
    # one table of all kept bags, recording after recording; bag_id is the running number 0 ... n - 1
    bags = pd.concat([pd.read_csv(OUT / f"{r['person']}_{r['task']}_bags.csv") for r in ok], ignore_index=True)
    bags.insert(0, 'bag_id', np.arange(len(bags)))
    (V5 / 'manifests').mkdir(exist_ok=True)
    bags.to_csv(V5 / 'manifests' / 'mmn_bags_v5.csv', index=False)
    print(f'finished: {len(ok)} ok, {len(res) - len(ok)} failed; {len(bags)} bags ({int(bags.label.sum())} change, {int((bags.label == 0).sum())} repeat) '
          f'from {bags.person.nunique()} participants', flush=True)


if __name__ == '__main__':
    main()
