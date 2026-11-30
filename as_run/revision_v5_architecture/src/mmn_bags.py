"""MMN bags of revision v5 (RECONSTRUCTION_PROTOCOL.md, Part M).  Labels come from the stimulus triggers only.

Data: Dataset/MMN Data (BioSemi, 1024 Hz, 64 scalp channels + 8 EXG + Status; no documentation).  Auditory
recordings as, ac, ascr (run-001) of the 22 participants sub-01 ... sub-22 (sub-000 is a pilot and is not used).
Trigger codes (verified from the Status channel): 1..12 = position of a stimulus inside a run of identical stimuli
(1 = the first stimulus after a change), 100 + position = catch stimulus at that position (button response, code
15), 201..220 = lead-in.  Stimulus onset asynchrony about 1.003 s.

Bag (geometry of the Jin bags: five 2-s instances): the 10 s [t - 8, t + 2) s around a TARGET stimulus at t,
which starts the last instance.  Two classes with identical preceding sequence structure:
  change (label 1)            the target is a change (position 1) and the previous run had exactly 9 stimuli, so
                              the 8 stimuli before the target are positions 2..9 of one run;
  established repeat (label 0) the target is position 10 of a run of at least 11 stimuli, so the 8 stimuli before
                              it are positions 2..9 of the same run.
In both classes the run's own change lies 9 stimuli (about 9.03 s) before the target, outside the bag; the stimulus
after the target is position 2 (change) or 11 (repeat).  Physical stimulus identity is not coded in the triggers;
in a roving sequence the same stimulus is first a change and later a repeat.
Exclusions (label-blind except for the class definition): a catch stimulus among the 11 stimuli from the run start
to the stimulus after the target; a response or lead-in code inside the read window [t - 8.5, t + 2.5] s; an
onset interval outside [0.99, 1.02] s among those 11 stimuli; a read window outside the recording; a repeat bag
that overlaps a change bag of the same recording (it would start 1 s before that change bag ends).

Signal path (as for Jin): 64 scalp channels in microvolts; channels flagged per recording (robust z > 4 of the log
median absolute first difference, computed on the whole recording, label-blind); average reference over unflagged
channels; channel mean removed; zero-phase FIR low-pass at 45 Hz (513 taps at 1024 Hz, Hamming, FFT convolution
inside the read window; 0.5-s margins); every 8th sample kept (128 Hz); linear detrend inside each 2-s instance;
channel z-score over the bag (no instance masks: the raw recordings carry no artefact annotations).

Run:  python src/mmn_bags.py [workers]  ->  cache/mmn_bags_v5/ (per recording X.npy float16, scale_uV.npy, bad.npy,
      bags.csv) and manifests/mmn_bags_v5.csv, cache/mmn_bags_v5/manifest.json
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

V5 = Path(__file__).resolve().parents[1]
MMN = Path('/media/shailendra-yadav/DATA1/IIT Roorkee/IIT Roorkee/Dataset/MMN Data')
OUT = V5 / 'cache' / 'mmn_bags_v5'
TASKS = ('as', 'ac', 'ascr')
SF_IN, DECIM = 1024.0, 8
PRE, POST, MARGIN = 8.0, 2.0, 0.5
N_INST, INST = 5, 256
FIR = signal.firwin(513, 45.0, fs=SF_IN, window='hamming')
BIOSEMI64 = ['Fp1', 'AF7', 'AF3', 'F1', 'F3', 'F5', 'F7', 'FT7', 'FC5', 'FC3', 'FC1', 'C1', 'C3', 'C5', 'T7', 'TP7', 'CP5', 'CP3', 'CP1', 'P1', 'P3', 'P5', 'P7',
             'P9', 'PO7', 'PO3', 'O1', 'Iz', 'Oz', 'POz', 'Pz', 'CPz', 'Fpz', 'Fp2', 'AF8', 'AF4', 'AFz', 'Fz', 'F2', 'F4', 'F6', 'F8', 'FT8', 'FC6', 'FC4',
             'FC2', 'FCz', 'Cz', 'C2', 'C4', 'C6', 'T8', 'TP8', 'CP6', 'CP4', 'CP2', 'P2', 'P4', 'P6', 'P8', 'P10', 'PO8', 'PO4', 'O2']


def recordings():
    out = []
    for k in range(1, 23):
        folder = MMN / f'sub-{k:02d}'
        for task in TASKS:
            hits = sorted(folder.glob(f'*_task-{task}_run-001.bdf'))
            if len(hits) == 1:
                out.append(dict(person=f'sub-{k:02d}', task=task, path=str(hits[0])))
            elif len(hits) > 1:
                raise RuntimeError(f'ambiguous files for {folder.name} {task}: {hits}')
    return out


def stimulus_table(raw):
    ev = mne.find_events(raw, stim_channel='Status', shortest_event=1, mask=0xFFFF, mask_type='and', consecutive=True, initial_event=True, verbose='ERROR')
    t = ev[:, 0] / raw.info['sfreq']
    code = ev[:, 2]
    stim = (code >= 1) & (code <= 12) | (code >= 101) & (code <= 112)
    s = pd.DataFrame(dict(t=t[stim], code=code[stim]))
    s['catch'] = s.code > 100
    s['pos'] = np.where(s.catch, s.code - 100, s.code)
    other = pd.DataFrame(dict(t=t[~stim], code=code[~stim]))
    return s.reset_index(drop=True), other


def candidates(s, other, duration):
    """Change and repeat targets with the matched sequence structure, and the reason any candidate is excluded."""
    pos, catch, t = s.pos.to_numpy(), s.catch.to_numpy(), s.t.to_numpy()
    rows = []
    for i in range(9, len(s) - 1):
        ctx = pos[i - 9:i]                                                      # the 9 stimuli before the target
        if pos[i] == 1 and np.array_equal(ctx, np.arange(1, 10)):
            label = 1
        elif pos[i] == 10 and np.array_equal(ctx, np.arange(1, 10)) and pos[i + 1] == 11:
            label = 0
        else:
            continue
        reason = ''
        seq = slice(i - 9, i + 2)
        if catch[seq].any():
            reason = 'catch stimulus in the sequence'
        ioi = np.diff(t[seq])
        if not reason and (ioi.min() < 0.99 or ioi.max() > 1.02):
            reason = 'irregular onset interval'
        lo, hi = t[i] - PRE - MARGIN, t[i] + POST + MARGIN
        if not reason and ((other.t > lo) & (other.t < hi)).any():
            reason = 'response or lead-in code in the window'
        if not reason and (lo < 0 or hi > duration):
            reason = 'window outside the recording'
        rows.append(dict(stim_index=i, t=t[i], label=label, next_pos=int(pos[i + 1]), reason=reason))
    c = pd.DataFrame(rows)
    if len(c):
        ch = c[(c.label == 1) & (c.reason == '')]
        for j in c.index[(c.label == 0) & (c.reason == '')]:
            if ((c.loc[j, 't'] - PRE < ch.t + POST) & (c.loc[j, 't'] + POST > ch.t - PRE)).any():
                c.loc[j, 'reason'] = 'overlaps a change bag'
    return c


def channel_flags(x):
    """Robust z > 4 of the log median absolute first difference (recording level; label-blind)."""
    amp = np.log10(np.median(np.abs(np.diff(x, axis=1)), axis=1) + 1e-30)
    med = np.median(amp)
    z = (amp - med) / (1.4826 * np.median(np.abs(amp - med)) + 1e-12)
    return np.abs(z) > 4


def one(rec):
    t0 = time.time()
    try:
        raw = mne.io.read_raw_bdf(rec['path'], preload=False, verbose='ERROR')
        sf = float(raw.info['sfreq'])
        assert sf == SF_IN, sf
        names = raw.ch_names[:64]
        assert names == BIOSEMI64, f'channel order differs: {names[:5]}'
        dur = raw.n_times / sf
        s, other = stimulus_table(raw)
        cand = candidates(s, other, dur)
        x_all = raw.get_data(picks=np.arange(64)) * 1e6
        bad = channel_flags(x_all)
        keep = cand[cand.reason == ''].reset_index(drop=True)
        X, scale = [], []
        n_read = int(round((PRE + POST + 2 * MARGIN) * sf))
        m0 = int(round(MARGIN * sf))
        for _, r in keep.iterrows():
            start = int(round((r.t - PRE - MARGIN) * sf))
            x = x_all[:, start:start + n_read].copy()
            x -= x[~bad].mean(axis=0, keepdims=True)
            x -= x.mean(axis=1, keepdims=True)
            x = signal.fftconvolve(x, FIR[None, :], mode='same', axes=1)
            x = x[:, m0:m0 + int(round((PRE + POST) * sf)):DECIM]
            assert x.shape[1] == N_INST * INST, x.shape
            x = signal.detrend(x.reshape(64, N_INST, INST), axis=2, type='linear').reshape(64, -1)
            sd = x.std(axis=1)
            flat = ~(sd > 1e-9)
            x = (x - x.mean(axis=1, keepdims=True)) / np.where(flat, 1.0, sd)[:, None]
            x[bad | flat] = 0.0
            X.append(x.astype(np.float16))
            scale.append(sd.astype(np.float32))
        stem = f"{rec['person']}_{rec['task']}"
        X = np.stack(X) if X else np.zeros((0, 64, N_INST * INST), np.float16)
        np.save(OUT / f'{stem}_X.npy', X)
        np.save(OUT / f'{stem}_scale_uV.npy', np.stack(scale) if scale else np.zeros((0, 64), np.float32))
        np.save(OUT / f'{stem}_bad.npy', bad)
        keep.assign(person=rec['person'], task=rec['task'], bag_row=np.arange(len(keep))).to_csv(OUT / f'{stem}_bags.csv', index=False)
        cand.assign(person=rec['person'], task=rec['task']).to_csv(OUT / f'{stem}_candidates.csv', index=False)
        codes = pd.concat([s.code, other.code]).value_counts().sort_index()
        return dict(person=rec['person'], task=rec['task'], file=Path(rec['path']).name, status='ok', duration_s=round(dur, 1),
                    n_stimuli=int(len(s)), n_catch=int(s.catch.sum()), n_changes=int((s.pos == 1).sum() - 0), codes={int(k): int(v) for k, v in codes.items()},
                    ioi_median_s=float(np.median(np.diff(s.t))), candidates_change=int((cand.label == 1).sum()) if len(cand) else 0,
                    candidates_repeat=int((cand.label == 0).sum()) if len(cand) else 0, kept_change=int((keep.label == 1).sum()), kept_repeat=int((keep.label == 0).sum()),
                    excluded={k: int(v) for k, v in cand[cand.reason != ''].reason.value_counts().items()} if len(cand) else {},
                    flagged_channels=[names[j] for j in np.flatnonzero(bad)], seconds=round(time.time() - t0, 1),
                    sha256_X=hashlib.sha256((OUT / f'{stem}_X.npy').read_bytes()).hexdigest())
    except Exception as exc:                                                    # recorded, never dropped silently
        return dict(person=rec['person'], task=rec['task'], status='FAILED', error=f'{type(exc).__name__}: {exc}', seconds=round(time.time() - t0, 1))


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    OUT.mkdir(parents=True, exist_ok=True)
    recs = recordings()
    print(f'{len(recs)} auditory recordings', flush=True)
    res = []
    with Pool(workers) as pool:
        for r in pool.imap_unordered(one, recs):
            res.append(r)
            print(r['person'], r['task'], r['status'], r.get('kept_change'), r.get('kept_repeat'), r.get('excluded', r.get('error')), f"{r['seconds']} s", flush=True)
    res = sorted(res, key=lambda r: (r['person'], TASKS.index(r['task'])))
    man = dict(version='mmn_bags_v5', created=time.strftime('%Y-%m-%d %H:%M:%S'), source=str(MMN),
               parameters=dict(bag_s=[-PRE, POST], instances=N_INST, samples_per_instance=INST, sfreq_out=SF_IN / DECIM, fir='firwin(513, 45 Hz, hamming) zero-phase',
                               reference='average of unflagged channels', detrend='linear per instance', normalisation='channel-wise z-score over the bag',
                               flags='robust z > 4 of log median |first difference| per recording', dtype='float16'),
               recordings=res)
    (OUT / 'manifest.json').write_text(json.dumps(man, indent=1))
    ok = [r for r in res if r['status'] == 'ok']
    bags = pd.concat([pd.read_csv(OUT / f"{r['person']}_{r['task']}_bags.csv") for r in ok], ignore_index=True)
    bags.insert(0, 'bag_id', np.arange(len(bags)))
    (V5 / 'manifests').mkdir(exist_ok=True)
    bags.to_csv(V5 / 'manifests' / 'mmn_bags_v5.csv', index=False)
    print(f'finished: {len(ok)} ok, {len(res) - len(ok)} failed; {len(bags)} bags ({int(bags.label.sum())} change, {int((bags.label == 0).sum())} repeat) '
          f'from {bags.person.nunique()} participants', flush=True)


if __name__ == '__main__':
    main()
