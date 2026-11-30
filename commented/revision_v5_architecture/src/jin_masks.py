"""Label-blind segment masks and probe exclusions for the Jin bags (paper Sec. III, "Jin data").

Commented edition (30 Nov 2026) of ``revision_v5_architecture/src/jin_masks.py``.  The executable code is identical
to the as-run file (``as_run/revision_v5_architecture/src/jin_masks.py``); only comments and docstrings differ
(``verify_same_code.py``).

What the file does
------------------
For every probe of the binary analysis of the v3 stage of this project (2,424 probes) it examines the 10-s bag:
the five 2-s segments (instances) from t0 - 11 s to t0 - 1 s, where t0 is the onset of the first probe question
on the EEG clock.  It makes two checks, items 1 and 2 of Part J3 of the protocol; the protocol was fixed before
any assessment in this study.

Stall check
    The onsets of the task stimuli (words of the sustained-attention task, displays of the visual-search task)
    are taken from the behaviour logs and mapped to the EEG clock with the affine fit of each recording.  The
    script measures the longest stretch without a stimulus onset inside the window [t0 - 11.5, t0 - 0.5] s: the
    bag and 0.5 s on either side, the filter margin of the extraction.  A probe with a stretch longer than 10 s
    is excluded: its EEG does not come from task performance.  This excludes one probe (sub30_1, probe 22), whose
    window holds no task stimulus at all; it lies inside a 21.9-s program stall within a trial (protocol J3).
    Among the included probes the longest stretch is 8.8 s.
Artefact marks
    The BAD_ptp annotations of the group's ICA pipeline are read from its cleaned files.  Only the marks are
    used; the EEG of the study comes from the raw recordings (protocol J1).  Every mark is 1 s long, and the
    onsets are on the clock of the BDF recording (protocol J3).  A segment that overlaps a mark is masked (m_i = 0
    in the paper): 327 segments in 155 of the included bags.  A probe whose five segments are all masked is
    excluded: 7 probes.

This leaves 2,416 probes.  The script is label-blind: it never uses the label column of the probe manifest.  It
uses the column ``in_binary_analysis``, which says that a probe has a binary label and was accepted, not which
label it has.

Inputs
------
``revision_v3/manifests/probe_manifest_v3.csv``
    The probes; used columns: in_binary_analysis, recording, row, probe_in_recording, t0_eeg_seconds.
``Dataset/Jin_Label_details/beh/subject-<participant code>_s<session>.csv``
    Behaviour logs with the stimulus onsets in milliseconds on the clock of the experiment program.
``Jin_gap_check/cache/<recording>/done.json``
    Scale and offset of the fit from that clock to the EEG clock (computed at the v2 stage).
``<ICA>/<recording>_clean_raw.fif``
    Cleaned files of the group's ICA pipeline; only their annotations are read.

Outputs (folder ``manifests/``)
-------------------------------
``jin_instances_v5.csv``
    One row per probe: the stall measure, the five segment flags ``inst0_ok`` ... ``inst4_ok``, ``included`` and
    the reason for an exclusion.  ``data_jin.load`` reads this table; its hash is part of the data fingerprint that
    every Jin fit stores.
``jin_bad_ptp_marks_v5.csv``
    Every BAD_ptp mark that was read: recording, onset and duration in seconds.
``jin_instances_v5.json``
    Counts, the hashes of the behaviour logs and the hash of the table of marks.

How to run
----------
``python src/jin_masks.py`` (no arguments).  It needs the behaviour logs and the cache of the v2 stage next to
this folder and the ICA outputs at the absolute path ``ICA`` below, and it overwrites the three outputs.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# make the loader importable when this file is run as a script from any folder
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_jin as D                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]                   # .../revision_v5_architecture
WORK = V5.parent                                           # project folder that holds the earlier stages
BEH = WORK / 'Dataset' / 'Jin_Label_details' / 'beh'       # behaviour logs, one CSV per recording
V2CACHE = WORK / 'Jin_gap_check' / 'cache'                 # v2-stage cache; done.json holds the clock fit
# cleaned files of the group's ICA pipeline (absolute path on the computer that ran the study)
ICA = Path('/media/shailendra-yadav/New Volume/IIT Roorkee/IIT Roorkee/ICA_Picard/outputs/Jin_Data_Picard')
# log column with the stimulus onset in milliseconds: word onset (sart), search-display onset (vs)
CLOCK = {'sart': 'time_word_onset_trigger', 'vs': 'time_search_display_onset_trigger'}
STALL_S = 10.0                                             # seconds without a stimulus that count as a stall (J3)
N_INST = 5                                                 # segments of the 10-s bag


def stimulus_times(rec):
    """Onsets of all task stimuli of a recording on the EEG clock.

    Parameters
    ----------
    rec : str
        Recording, 'sub<participant code>_<session>', for example 'sub30_1'.

    Returns
    -------
    t : float array
        Stimulus onsets in seconds on the EEG clock, sorted.
    sha : str
        SHA-256 of the behaviour log, stored in the summary as a record of the input.

    Notes
    -----
    The log holds times in milliseconds on the clock of the experiment program.  The cache of the v2 stage holds,
    for every recording, the fit ``EEG seconds = clock_scale * log seconds + clock_offset``; its residual is at
    most 2.98 ms (protocol J1).
    """
    s, ses = map(int, re.fullmatch(r'sub(\d+)_(\d+)', rec).groups())           # participant code, session
    # every cell is read as text; empty cells stay empty strings and become NaN in the conversion below
    b = pd.read_csv(BEH / f'subject-{s}_s{ses}.csv', dtype=str, encoding='utf-8', encoding_errors='replace',
                    keep_default_na=False)
    # rows of the sustained-attention task take the word onset, all other rows the search-display onset;
    # milliseconds -> seconds.  Rows without a number in that column give NaN.
    t = np.where(b.task == 'sart', pd.to_numeric(b[CLOCK['sart']], errors='coerce'),
                 pd.to_numeric(b[CLOCK['vs']], errors='coerce')) / 1000.0
    done = json.loads((V2CACHE / rec / 'done.json').read_text())
    t = done['clock_scale'] * t[np.isfinite(t)] + done['clock_offset']         # NaN dropped; log -> EEG seconds
    return np.sort(t), hashlib.sha256((BEH / f'subject-{s}_s{ses}.csv').read_bytes()).hexdigest()


def bad_marks(rec):
    """Onsets and durations of the BAD_ptp marks of a recording.

    Parameters
    ----------
    rec : str
        Recording, as in ``stimulus_times``.

    Returns
    -------
    on, du : float arrays (marks,)
        Onset and duration of every annotation named exactly 'BAD_ptp', in seconds.  The onsets are on the
        clock of the BDF recording (protocol J3), the clock of t0.

    Notes
    -----
    Only the annotations of the cleaned file are read, not its EEG.  MNE is imported here, so the rest of the
    module can be imported without it.
    """
    import mne
    ann = mne.read_annotations(ICA / f'{rec}_clean_raw.fif')
    keep = np.array([d == 'BAD_ptp' for d in ann.description])
    on, du = np.asarray(ann.onset)[keep], np.asarray(ann.duration)[keep]
    return on, du


def main():
    """Check every probe of the binary analysis and write the three output files."""
    man = pd.read_csv(D.MANIFESTS / 'probe_manifest_v3.csv')
    use = man[man.in_binary_analysis].reset_index(drop=True)       # 2,424 probes; the label column is not used
    rows, inputs, ann_rows = [], {}, []
    for rec, g in use.groupby('recording', sort=False):            # recording by recording, in manifest order
        stim, hb = stimulus_times(rec)                             # stimulus onsets (EEG seconds); hash of the log
        on, du = bad_marks(rec)                                    # artefact marks (seconds)
        inputs[rec] = dict(behaviour_log_sha256=hb, n_bad_ptp_marks=int(len(on)), bad_ptp_seconds=float(du.sum()))
        ann_rows += [dict(recording=rec, onset_s=float(o), duration_s=float(d)) for o, d in zip(on, du)]
        for _, r in g.iterrows():
            t0 = float(r.t0_eeg_seconds)                           # onset of the first probe question (EEG s)
            # stall check on the 10 s of the bag and 0.5 s on either side (the filter margin of the extraction)
            lo, hi = t0 - 11.5, t0 - 0.5
            inside = stim[(stim >= lo) & (stim <= hi)]             # stimulus onsets inside the window
            # longest stretch without an onset, in seconds; the two ends of the window count as limits, so a
            # window without any stimulus gives 11.0
            stretch = float(np.max(np.diff(np.r_[lo, inside, hi])))
            ok = []
            for k in range(N_INST):
                a, b = t0 - 11.0 + 2 * k, t0 - 9.0 + 2 * k         # segment k covers [a, b] s
                # the segment is unmasked if no mark [on, on + du] overlaps it; touching at an edge is no overlap
                ok.append(not bool(np.any((on < b) & (on + du > a))))
            n_valid = int(sum(ok))                                 # unmasked segments of the bag
            # the stall is tested first; a bag with no unmasked segment gives the model nothing to encode
            reason = 'no task stimulus in the window (stall)' if stretch > STALL_S else (
                'every instance overlaps a BAD_ptp mark' if n_valid == 0 else '')
            rows.append(dict(manifest_row=int(r.row), recording=rec, probe_in_recording=int(r.probe_in_recording),
                             t0_eeg_seconds=t0,
                             n_task_stimuli_in_window=int(len(inside)), max_stimulus_free_s=round(stretch, 4),
                             **{f'inst{k}_ok': bool(ok[k]) for k in range(N_INST)}, n_valid_instances=n_valid,
                             included=reason == '', exclusion_reason=reason))
    out = pd.DataFrame(rows)                                       # one row per probe, in manifest order
    ann = pd.DataFrame(ann_rows)                                   # one row per mark
    out.to_csv(V5 / 'manifests' / 'jin_instances_v5.csv', index=False)
    ann.to_csv(V5 / 'manifests' / 'jin_bad_ptp_marks_v5.csv', index=False)
    inc = out[out.included]
    # counts for the record.  The protocol (J3) quotes them: 2,416 probes; 1 + 7 excluded; 327 segments masked
    # in 155 bags.  The paper gives the probes and the exclusions.
    summary = dict(
        probes_in_v3_binary_analysis=int(len(out)), included=int(out.included.sum()),
        excluded={k: int(v) for k, v in out[~out.included].exclusion_reason.value_counts().items()},
        instances_masked_among_included=int((~inc[[f'inst{k}_ok' for k in range(N_INST)]].to_numpy()).sum()),
        instances_among_included=int(len(inc) * N_INST),
        bags_with_masked_instances=int((inc.n_valid_instances < N_INST).sum()),
        valid_instances_distribution={int(k): int(v)
                                      for k, v in inc.n_valid_instances.value_counts().sort_index().items()},
        stall_threshold_s=STALL_S,
        max_stimulus_free_s_quantiles=out.max_stimulus_free_s.quantile([.5, .99, 1]).round(3).to_dict(),
        bad_ptp_marks_table_sha256=hashlib.sha256(ann.to_csv(index=False).encode()).hexdigest(),
        ica_folder=str(ICA), per_recording=inputs)
    (V5 / 'manifests' / 'jin_instances_v5.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_recording'}, indent=1))


if __name__ == '__main__':
    main()
