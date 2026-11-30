"""Jin window checks and instance masks of revision v5 (fixed before any v5 fit; RECONSTRUCTION_PROTOCOL.md, Jin input).

For every probe of the v3 binary analysis (bags = the last five 2-s instances, [t0-11, t0-1] s on the EEG clock):

  stall check     onsets of the task stimuli (SART words, visual-search displays) from the behaviour logs, mapped to
                  the EEG clock with each recording's affine fit (Jin_gap_check cache, done.json); the longest
                  stimulus-free stretch inside the read window [t0-11.5, t0-0.5] s.  A probe whose window holds NO task
                  stimulus (stretch > 10 s; normal spacing is at most about 8.5 s) is excluded: its EEG does not
                  come from task performance (an in-trial program stall).
  artefact marks  the BAD_ptp annotations of the group's ICA pipeline (ICA_Picard/outputs/Jin_Data_Picard/
                  <rec>_clean_raw.fif, read with mne.read_annotations; first_samp 0 and orig_time = BDF start, so the
                  onsets are on the BDF clock).  An instance overlapping a mark is masked; a bag without any unmasked
                  instance is excluded.
Labels are not read by this script.  Writes manifests/jin_instances_v5.csv and manifests/jin_instances_v5.json.

Run:  python src/jin_masks.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_jin as D                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]
WORK = V5.parent
BEH = WORK / 'Dataset' / 'Jin_Label_details' / 'beh'
V2CACHE = WORK / 'Jin_gap_check' / 'cache'
ICA = Path('/media/shailendra-yadav/New Volume/IIT Roorkee/IIT Roorkee/ICA_Picard/outputs/Jin_Data_Picard')
CLOCK = {'sart': 'time_word_onset_trigger', 'vs': 'time_search_display_onset_trigger'}
STALL_S = 10.0
N_INST = 5


def stimulus_times(rec):
    s, ses = map(int, re.fullmatch(r'sub(\d+)_(\d+)', rec).groups())
    b = pd.read_csv(BEH / f'subject-{s}_s{ses}.csv', dtype=str, encoding='utf-8', encoding_errors='replace', keep_default_na=False)
    t = np.where(b.task == 'sart', pd.to_numeric(b[CLOCK['sart']], errors='coerce'), pd.to_numeric(b[CLOCK['vs']], errors='coerce')) / 1000.0
    done = json.loads((V2CACHE / rec / 'done.json').read_text())
    t = done['clock_scale'] * t[np.isfinite(t)] + done['clock_offset']
    return np.sort(t), hashlib.sha256((BEH / f'subject-{s}_s{ses}.csv').read_bytes()).hexdigest()


def bad_marks(rec):
    import mne
    ann = mne.read_annotations(ICA / f'{rec}_clean_raw.fif')
    keep = np.array([d == 'BAD_ptp' for d in ann.description])
    on, du = np.asarray(ann.onset)[keep], np.asarray(ann.duration)[keep]
    return on, du


def main():
    man = pd.read_csv(D.MANIFESTS / 'probe_manifest_v3.csv')
    use = man[man.in_binary_analysis].reset_index(drop=True)
    rows, inputs, ann_rows = [], {}, []
    for rec, g in use.groupby('recording', sort=False):
        stim, hb = stimulus_times(rec)
        on, du = bad_marks(rec)
        inputs[rec] = dict(behaviour_log_sha256=hb, n_bad_ptp_marks=int(len(on)), bad_ptp_seconds=float(du.sum()))
        ann_rows += [dict(recording=rec, onset_s=float(o), duration_s=float(d)) for o, d in zip(on, du)]
        for _, r in g.iterrows():
            t0 = float(r.t0_eeg_seconds)
            lo, hi = t0 - 11.5, t0 - 0.5
            inside = stim[(stim >= lo) & (stim <= hi)]
            stretch = float(np.max(np.diff(np.r_[lo, inside, hi])))
            ok = []
            for k in range(N_INST):
                a, b = t0 - 11.0 + 2 * k, t0 - 9.0 + 2 * k
                ok.append(not bool(np.any((on < b) & (on + du > a))))
            n_valid = int(sum(ok))
            reason = 'no task stimulus in the window (stall)' if stretch > STALL_S else ('every instance overlaps a BAD_ptp mark' if n_valid == 0 else '')
            rows.append(dict(manifest_row=int(r.row), recording=rec, probe_in_recording=int(r.probe_in_recording), t0_eeg_seconds=t0,
                             n_task_stimuli_in_window=int(len(inside)), max_stimulus_free_s=round(stretch, 4),
                             **{f'inst{k}_ok': bool(ok[k]) for k in range(N_INST)}, n_valid_instances=n_valid,
                             included=reason == '', exclusion_reason=reason))
    out = pd.DataFrame(rows)
    ann = pd.DataFrame(ann_rows)
    out.to_csv(V5 / 'manifests' / 'jin_instances_v5.csv', index=False)
    ann.to_csv(V5 / 'manifests' / 'jin_bad_ptp_marks_v5.csv', index=False)
    inc = out[out.included]
    summary = dict(
        probes_in_v3_binary_analysis=int(len(out)), included=int(out.included.sum()),
        excluded={k: int(v) for k, v in out[~out.included].exclusion_reason.value_counts().items()},
        instances_masked_among_included=int((~inc[[f'inst{k}_ok' for k in range(N_INST)]].to_numpy()).sum()),
        instances_among_included=int(len(inc) * N_INST),
        bags_with_masked_instances=int((inc.n_valid_instances < N_INST).sum()),
        valid_instances_distribution={int(k): int(v) for k, v in inc.n_valid_instances.value_counts().sort_index().items()},
        stall_threshold_s=STALL_S, max_stimulus_free_s_quantiles=out.max_stimulus_free_s.quantile([.5, .99, 1]).round(3).to_dict(),
        bad_ptp_marks_table_sha256=hashlib.sha256(ann.to_csv(index=False).encode()).hexdigest(),
        ica_folder=str(ICA), per_recording=inputs)
    (V5 / 'manifests' / 'jin_instances_v5.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_recording'}, indent=1))


if __name__ == '__main__':
    main()
