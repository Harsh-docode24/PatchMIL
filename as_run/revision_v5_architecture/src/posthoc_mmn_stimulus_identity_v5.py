"""POST HOC (RECONSTRUCTION_PROTOCOL.md, Addendum 5, item 1): which sound was played at every stimulus of every bag.

The experiment's own sequence files (reference/mmn_semantic_sequences/*.csv, copied from the data owner's stimulus
repository; see PROVENANCE.txt there) list, for every trial of a condition, the train, the position in the train, the
sound file, the fixation-cross orientation and the event code.  This script
  1. reads the Status channel of the 65 auditory recordings, one event per trigger pulse (the value held longest in
     the pulse, so that 1-2-sample transition values do not count), and checks that the recorded code sequence of
     every recording equals the sequence file of its condition;
  2. attaches the sequence-file row to every stimulus and so to the eight stimuli before each target, the target and
     the stimulus after it, for the 1,496 bags of manifests/mmn_bags_v5.csv;
  3. describes, per condition and class, which sounds serve as context and as target, how many sounds occur in both
     classes, the tone frequencies (condition as) and the fixation-cross orientation.
No score is computed and nothing frozen is changed.

Run:  PYTHONDONTWRITEBYTECODE=1 python -B src/posthoc_mmn_stimulus_identity_v5.py [workers]
Output: results/posthoc_20261122/mmn_stimulus_identity.{txt,json}, mmn_stimulus_identity_bags.csv,
        mmn_stimulus_identity_trains.csv
"""
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

V5 = Path(__file__).resolve().parents[1]
REF = V5 / 'reference' / 'mmn_semantic_sequences'
OUT = V5 / 'results' / 'posthoc_20261122'
RAW_ROOTS = [Path('/media/shailendra-yadav/DATA1/IIT Roorkee/IIT Roorkee/Dataset/MMN Data'),
             Path('/media/shailendra-yadav/DATA/IIT Roorkee/IIT Roorkee/Dataset/MMN Data')]
SEQ = {'as': 'as_conditions.csv', 'ac': 'aci_conditions.csv', 'ascr': 'acs_conditions.csv'}
SF = 1024


def is_trial(code):
    return (1 <= code <= 12) or (101 <= code <= 112) or (201 <= code <= 220)


def read_pulses(path):
    """One row per trigger pulse (a stretch of non-zero Status values): onset sample, the value held longest, length."""
    import mne
    raw = mne.io.read_raw_bdf(path, preload=False, verbose='ERROR')
    assert float(raw.info['sfreq']) == SF
    v = raw.get_data(picks=[raw.ch_names.index('Status')])[0].astype(np.int64) & 0xFFFF
    edge = np.diff(np.concatenate([[0], (v != 0).astype(np.int8), [0]]))
    on, off = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
    code, mixed = [], 0
    for a, b in zip(on, off):
        vals, cnt = np.unique(v[a:b], return_counts=True)
        code.append(int(vals[np.argmax(cnt)]))
        mixed += len(vals) > 1
    return on, np.array(code), off - on, mixed, raw.n_times


def one(job):
    person, task, path, t, labels, seq_codes = job
    on, code, length, mixed, n_times = read_pulses(path)
    trial = np.array([is_trial(c) for c in code])
    rec = code[trial]
    same = len(rec) == len(seq_codes) and np.array_equal(rec, seq_codes)
    row_of_pulse = np.full(len(code), -1)
    row_of_pulse[trial] = np.arange(trial.sum())
    rows = []
    for tt, lab in zip(t, labels):
        s = int(round(tt * SF))
        j = np.flatnonzero((np.abs(on - s) <= 3) & trial)
        assert len(j) == 1, (person, task, tt, j)
        j = int(j[0])
        assert code[j] == (1 if lab == 1 else 10), (person, task, tt, code[j], lab)
        rows.append(int(row_of_pulse[j]))
    return dict(person=person, task=task, n_pulses=int(len(code)), n_trial_pulses=int(trial.sum()), pulses_with_two_values=int(mixed),
                sequence_identical=bool(same), other_codes={int(k): int(n) for k, n in zip(*np.unique(code[~trial], return_counts=True))},
                rows=rows, pulse_ms_median=float(np.median(length) / SF * 1000))


def freq(name):
    m = re.fullmatch(r'stim_(\d+)Hz\.wav', name)
    return int(m[1]) if m else np.nan


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    OUT.mkdir(parents=True, exist_ok=True)
    root = next(r for r in RAW_ROOTS if r.exists())
    man = pd.read_csv(V5 / 'manifests' / 'mmn_bags_v5.csv')
    seq = {k: pd.read_csv(REF / f) for k, f in SEQ.items()}
    jobs = []
    for (person, task), g in man.groupby(['person', 'task'], sort=False):
        hits = sorted((root / person).glob(f'*_task-{task}_run-001.bdf'))
        assert len(hits) == 1
        jobs.append((person, task, str(hits[0]), g.t.to_numpy(), g.label.to_numpy(), seq[task].event_code.to_numpy()))
    with Pool(workers) as pool:
        res = pool.map(one, jobs)
    res = {(r['person'], r['task']): r for r in res}

    # ---- every bag: the sequence rows of its eleven stimuli (run start, positions 2-9, target, next)
    recs = []
    for (person, task), g in man.groupby(['person', 'task'], sort=False):
        s = seq[task]
        for (_, b), r in zip(g.iterrows(), res[(person, task)]['rows']):
            ctx, tgt, nxt, start = s.iloc[r - 8:r], s.iloc[r], s.iloc[r + 1], s.iloc[r - 9]
            eleven = s.iloc[r - 9:r + 2]
            assert tgt.event_code == (1 if b.label == 1 else 10)
            recs.append(dict(bag_id=int(b.bag_id), person=person, task=task, label=int(b.label), sequence_row=int(r), trial_number=int(tgt.trial_number),
                             context_train=int(ctx.train_index.iloc[0]), context_positions='-'.join(map(str, ctx.trial_in_train)),
                             context_one_sound=bool(ctx.stimulus_file.nunique() == 1 and ctx.train_index.nunique() == 1),
                             context_sound=ctx.stimulus_file.iloc[0], run_start_sound=start.stimulus_file, run_start_position=int(start.trial_in_train),
                             target_sound=tgt.stimulus_file, target_train=int(tgt.train_index), target_position=int(tgt.trial_in_train),
                             next_sound=nxt.stimulus_file, next_position=int(nxt.trial_in_train),
                             target_same_as_context=bool(tgt.stimulus_file == ctx.stimulus_file.iloc[0]),
                             next_same_as_target=bool(nxt.stimulus_file == tgt.stimulus_file),
                             cross=tgt.fixation_cross, cross_constant=bool(eleven.fixation_cross.nunique() == 1),
                             flip_code_among_eleven=bool((eleven.event_code > 100).any()),
                             context_hz=freq(ctx.stimulus_file.iloc[0]), target_hz=freq(tgt.stimulus_file)))
    B = pd.DataFrame(recs)
    B.to_csv(OUT / 'mmn_stimulus_identity_bags.csv', index=False)

    # ---- the sequence itself, train by train (the same for every participant of a condition)
    trains = []
    for task, s in seq.items():
        main_ = s[s.phase == 'main']
        for k, g in main_.groupby('train_index'):
            trains.append(dict(task=task, train_index=int(k), length=int(len(g)), sound=g.stimulus_file.iloc[0], one_sound=bool(g.stimulus_file.nunique() == 1),
                               flips=int((g.event_code > 100).sum()), hz=freq(g.stimulus_file.iloc[0])))
    T = pd.DataFrame(trains)
    T['previous_length'] = T.groupby('task').length.shift(1)
    T['previous_sound'] = T.groupby('task').sound.shift(1)
    T['sound_trains'] = T.groupby(['task', 'sound']).train_index.transform('count')
    T['context_of_kept_change_bags'] = [int(((B.task == r.task) & (B.label == 1) & (B.context_train == r.train_index)).sum()) for r in T.itertuples()]
    T['kept_repeat_bags'] = [int(((B.task == r.task) & (B.label == 0) & (B.context_train == r.train_index)).sum()) for r in T.itertuples()]
    T['target_of_kept_change_bags'] = [int(((B.task == r.task) & (B.label == 1) & (B.target_train == r.train_index)).sum()) for r in T.itertuples()]
    T.to_csv(OUT / 'mmn_stimulus_identity_trains.csv', index=False)

    L, J = [], dict(raw_root=str(root), recordings=len(res))
    L.append('POST HOC (Addendum 5, item 1): the sounds of every bag, from the experiment\'s own sequence files (auditory dataset)')
    L.append(f'raw files read from {root}; sequence files: reference/mmn_semantic_sequences/ (see PROVENANCE.txt)')
    n_same = sum(r['sequence_identical'] for r in res.values())
    J['recordings_with_sequence_identical_to_file'] = n_same
    J['pulses_with_two_values'] = int(sum(r['pulses_with_two_values'] for r in res.values()))
    J['trial_pulses_per_recording'] = sorted(set(r['n_trial_pulses'] for r in res.values()))
    other = {}
    for r in res.values():
        for k, n in r['other_codes'].items():
            other[k] = other.get(k, 0) + n
    J['other_codes'] = other
    L.append(f'recorded code sequence (practice 201-220, then positions 1-12 and 101-112) identical to the sequence file of the condition: {n_same} of {len(res)} recordings; '
             f'trial pulses per recording {J["trial_pulses_per_recording"]}; pulses holding a second value for 1-2 samples: {J["pulses_with_two_values"]}; '
             f'other codes (all recordings): {other}; median pulse length {np.median([r["pulse_ms_median"] for r in res.values()]):.1f} ms')
    chk = dict(bags=int(len(B)), context_one_sound=int(B.context_one_sound.sum()), context_positions_2_to_9=int((B.context_positions == '2-3-4-5-6-7-8-9').sum()),
               run_start_position_1=int((B.run_start_position == 1).sum()), run_start_same_sound=int((B.run_start_sound == B.context_sound).sum()),
               change_target_other_sound=int(((B.label == 1) & ~B.target_same_as_context).sum()), changes=int((B.label == 1).sum()),
               repeat_target_same_sound=int(((B.label == 0) & B.target_same_as_context).sum()), repeats=int((B.label == 0).sum()),
               next_same_as_target=int(B.next_same_as_target.sum()), cross_constant=int(B.cross_constant.sum()), flip_code_among_eleven=int(B.flip_code_among_eleven.sum()))
    J['bag_checks'] = chk
    L += ['', f'all {chk["bags"]} bags:',
          f'  the eight stimuli before the target are positions 2-9 of one train and one sound file: {chk["context_positions_2_to_9"]} and {chk["context_one_sound"]} bags',
          f'  the train starts 9 stimuli before the target with the same sound: {chk["run_start_position_1"]} and {chk["run_start_same_sound"]} bags',
          f'  change bags whose target is another sound file than its context: {chk["change_target_other_sound"]} of {chk["changes"]}',
          f'  repeat bags whose target is the same sound file as its context: {chk["repeat_target_same_sound"]} of {chk["repeats"]}',
          f'  the stimulus after the target is the same sound file as the target: {chk["next_same_as_target"]} bags',
          f'  fixation cross does not change over the eleven stimuli: {chk["cross_constant"]} bags; a flip code among them: {chk["flip_code_among_eleven"]} bags']
    J['by_condition'] = {}
    for task in ('as', 'ac', 'ascr'):
        b = B[B.task == task]
        c, r = b[b.label == 1], b[b.label == 0]
        cs, rs = set(c.context_sound), set(r.context_sound)
        ct, rt = set(c.target_sound), set(r.target_sound)
        d = dict(change_bags=int(len(c)), repeat_bags=int(len(r)), participants=int(b.person.nunique()),
                 context_sounds_change=len(cs), context_sounds_repeat=len(rs), context_sounds_in_both=len(cs & rs),
                 target_sounds_change=len(ct), target_sounds_repeat=len(rt), target_sounds_in_both=len(ct & rt),
                 change_bags_with_context_sound_also_in_repeat=int(c.context_sound.isin(rs).sum()),
                 repeat_bags_with_context_sound_also_in_change=int(r.context_sound.isin(cs).sum()),
                 change_bags_with_target_sound_also_a_repeat_target=int(c.target_sound.isin(rt).sum()),
                 repeat_bags_with_target_sound_also_a_change_target=int(r.target_sound.isin(ct).sum()),
                 distinct_context_trains_change=int(c.context_train.nunique()), distinct_context_trains_repeat=int(r.context_train.nunique()),
                 cross_horizontal_share_change=float((c.cross == 'horizontal').mean()), cross_horizontal_share_repeat=float((r.cross == 'horizontal').mean()))
        t = T[T.task == task]
        d['sequence'] = dict(trains=int(len(t)), sounds=int(t.sound.nunique()), sounds_used_in_two_trains=int((t.groupby('sound').size() == 2).sum()),
                             trains_one_sound=int(t.one_sound.sum()), successive_trains_same_sound=int((t.sound == t.previous_sound).sum()),
                             length_counts={int(k): int(n) for k, n in t.length.value_counts().sort_index().items()}, flips=int(t.flips.sum()))
        L += ['', f'condition {task}: {d["change_bags"]} change and {d["repeat_bags"]} repeat bags of {d["participants"]} participants',
              f'  sequence: {d["sequence"]["trains"]} trains, {d["sequence"]["sounds"]} sounds ({d["sequence"]["sounds_used_in_two_trains"]} used in two trains), '
              f'every train one sound: {d["sequence"]["trains_one_sound"]}, successive trains with the same sound: {d["sequence"]["successive_trains_same_sound"]}, '
              f'train lengths {d["sequence"]["length_counts"]}, cross flips {d["sequence"]["flips"]}',
              f'  context trains: change bags come from {d["distinct_context_trains_change"]} trains, repeat bags from {d["distinct_context_trains_repeat"]} trains',
              f'  context sounds: {d["context_sounds_change"]} in change bags, {d["context_sounds_repeat"]} in repeat bags, {d["context_sounds_in_both"]} in both '
              f'({d["change_bags_with_context_sound_also_in_repeat"]} change and {d["repeat_bags_with_context_sound_also_in_change"]} repeat bags have such a sound)',
              f'  target sounds: {d["target_sounds_change"]} in change bags, {d["target_sounds_repeat"]} in repeat bags, {d["target_sounds_in_both"]} in both '
              f'({d["change_bags_with_target_sound_also_a_repeat_target"]} change and {d["repeat_bags_with_target_sound_also_a_change_target"]} repeat bags have such a sound)',
              f'  fixation cross horizontal: {d["cross_horizontal_share_change"]:.3f} of change bags, {d["cross_horizontal_share_repeat"]:.3f} of repeat bags']
        if task == 'as':
            jump = (c.target_hz - c.context_hz).abs()
            d['tones'] = dict(context_hz_change=[float(c.context_hz.mean()), float(c.context_hz.median()), float(c.context_hz.min()), float(c.context_hz.max())],
                              context_hz_repeat=[float(r.context_hz.mean()), float(r.context_hz.median()), float(r.context_hz.min()), float(r.context_hz.max())],
                              target_hz_change=[float(c.target_hz.mean()), float(c.target_hz.median()), float(c.target_hz.min()), float(c.target_hz.max())],
                              target_hz_repeat=[float(r.target_hz.mean()), float(r.target_hz.median()), float(r.target_hz.min()), float(r.target_hz.max())],
                              change_jump_hz=[float(jump.min()), float(jump.median()), float(jump.max())],
                              change_bags_jump_at_most_50=int((jump <= 50).sum()), change_bags_jump_at_least_150=int((jump >= 150).sum()),
                              sequence_tone_range_hz=[float(t.hz.min()), float(t.hz.max())])
            x = d['tones']
            L += [f'  tones (mean, median, min, max Hz): context of change bags {x["context_hz_change"]}; context of repeat bags {x["context_hz_repeat"]}',
                  f'  tones: change targets {x["target_hz_change"]}; repeat targets {x["target_hz_repeat"]}',
                  f'  size of the change (min, median, max Hz): {x["change_jump_hz"]}; change bags with a jump of at most 50 Hz: {x["change_bags_jump_at_most_50"]}, '
                  f'of at least 150 Hz: {x["change_bags_jump_at_least_150"]}; tones of the sequence {x["sequence_tone_range_hz"]} Hz']
        J['by_condition'][task] = d
    (OUT / 'mmn_stimulus_identity.json').write_text(json.dumps(J, indent=1))
    (OUT / 'mmn_stimulus_identity.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L), flush=True)


if __name__ == '__main__':
    main()
