"""Model-ready EEG bags for the neural comparison (cache version: bags_v3).

Same recordings, probes, clock alignment and bad-channel flags as the classical analysis
(Jin_gap_check/cache, written by Jin_gap_check/extract_features.py).  Nothing is re-decided here: the
probe table (probes.csv) and the per-probe bad-channel flags (probe_bad.npy) are read from that cache.

For every probe accepted for the classical main subset (extraction ok and >= 31.5 s of uninterrupted
task EEG before the probe), labelled or not:
  read        raw BDF, 128 scalp channels, the 31 s from t0-31.5 s to t0-0.5 s, where t0 is the onset of
              the first probe question.  Nothing at or after t0-0.5 s is read.
  reference   average of the channels not flagged bad for this probe.
  low-pass    zero-phase FIR (257 taps, Hamming, cut-off 45 Hz at 512 Hz; reach 0.25 s), then every 4th
              sample is kept: 128 Hz.  The 0.5 s on each side of the bag is filter margin only.
  bag         the 30 s from t0-31 s to t0-1 s: 3840 samples.
  instances   15 non-overlapping 2-s instances of 256 samples; instance k covers [t0-31+2k, t0-29+2k] s.
  detrend     a linear trend is removed inside each instance.
  normalise   each channel is z-scored over the whole bag (its 15 detrended instances), from this bag only.
  store       float16 z-scored bag (probes x 128 x 3840); the per-channel SD in microvolts before
              z-scoring (amplitudes can be restored); the bad-channel flags; the probe table.
Channels flagged bad are stored as computed and are zeroed by the loader.

Run:  python extract_bags.py <project root with Dataset/ and Jin_gap_check/cache> <output dir> [workers]
"""
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal

VERSION = 'bags_v3'
SF_IN, DECIM, SF_OUT = 512.0, 4, 128.0
PRE, POST = 31.5, 0.5                    # seconds before t0 where the read segment starts / stops
MARGIN = 0.5                             # filter margin on each side of the bag
N_INST, INST = 15, 256                   # instances per bag, samples per instance at 128 Hz
MIN_HIST = 31.5
FIR = signal.firwin(257, 45.0, fs=SF_IN, window='hamming')


def one_recording(args):
    rec, root, out = args
    root, out = Path(root), Path(out)
    t_start = time.time()
    try:
        cache = root / 'Jin_gap_check' / 'cache' / rec
        meta = pd.read_csv(cache / 'probes.csv')
        bad_all = np.load(cache / 'probe_bad.npy')
        keep = meta.ok.to_numpy(bool) & (meta['hist'].to_numpy() >= MIN_HIST)
        raw = mne.io.read_raw_bdf(root / 'Dataset' / 'Jin_Data' / 'eeg' / f'{rec}.bdf', preload=False, verbose='ERROR')
        sf = float(raw.info['sfreq'])
        assert sf == SF_IN, sf
        names = raw.ch_names[:128]
        n_seg = int(round((PRE - POST) * sf))
        m0 = int(round(MARGIN * sf))
        X, scale, bads, rows = [], [], [], []
        for i in np.flatnonzero(keep):
            t0 = float(meta.t0.iloc[i])
            stop = int(round((t0 - POST) * sf))
            start = stop - n_seg
            if start < 0:
                continue
            x = raw.get_data(picks=np.arange(128), start=start, stop=stop) * 1e6          # microvolts
            bad = bad_all[i].astype(bool)
            x = x - x[~bad].mean(axis=0, keepdims=True)                                   # average reference over good channels
            x = x - x.mean(axis=1, keepdims=True)
            x = signal.fftconvolve(x, FIR[None, :], mode='same', axes=1)                  # zero-phase low-pass
            x = x[:, m0:n_seg - m0:DECIM]                                                 # the bag, 128 Hz
            assert x.shape[1] == N_INST * INST, x.shape
            x = signal.detrend(x.reshape(128, N_INST, INST), axis=2, type='linear').reshape(128, -1)
            sd = x.std(axis=1)
            flat = ~(sd > 1e-9)
            x = x / np.where(flat, 1.0, sd)[:, None]
            x[flat] = 0.0
            X.append(x.astype(np.float16)); scale.append(sd.astype(np.float32)); bads.append(bad | flat); rows.append(i)
        X, scale, bads = np.stack(X), np.stack(scale), np.stack(bads)
        m = meta.iloc[rows].reset_index(drop=True)
        np.save(out / f'{rec}_X.npy', X); np.save(out / f'{rec}_scale_uV.npy', scale); np.save(out / f'{rec}_bad.npy', bads)
        m.to_csv(out / f'{rec}_probes.csv', index=False)
        sha = {f: hashlib.sha256((out / f'{rec}_{f}').read_bytes()).hexdigest() for f in ('X.npy', 'scale_uV.npy', 'bad.npy', 'probes.csv')}
        return dict(recording=rec, status='ok', n_probes_in_cache=int(len(meta)), n_bags=int(len(m)), channels_first_last=[names[0], names[-1]],
                    sfreq_in=sf, median_scale_uV=float(np.median(scale[~bads])), bad_channels_median=float(np.median(bads.sum(axis=1))),
                    seconds=round(time.time() - t_start, 1), sha256=sha)
    except Exception as exc:                                                              # never drop a recording silently
        return dict(recording=rec, status='FAILED', error=f'{type(exc).__name__}: {exc}', seconds=round(time.time() - t_start, 1))


if __name__ == '__main__':
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    out.mkdir(parents=True, exist_ok=True)
    recs = sorted((d.name for d in (root / 'Jin_gap_check' / 'cache').glob('sub*_*') if (d / 'done.json').exists()),
                  key=lambda r: tuple(int(v) for v in r[3:].split('_')))
    done = {r['recording']: r for r in json.loads((out / 'manifest.json').read_text())['recordings']} if (out / 'manifest.json').exists() else {}
    todo = [r for r in recs if done.get(r, {}).get('status') != 'ok']
    print(f'{len(recs)} recordings, {len(todo)} to extract', flush=True)
    with Pool(workers) as pool:
        for res in pool.imap_unordered(one_recording, [(r, str(root), str(out)) for r in todo]):
            done[res['recording']] = res
            print(res['recording'], res['status'], res.get('n_bags', ''), f"{res['seconds']} s", res.get('error', ''), flush=True)
            manifest = dict(version=VERSION, created=time.strftime('%Y-%m-%d %H:%M:%S'), source_cache='Jin_gap_check/cache (extract_features.py)',
                            parameters=dict(read_window_s=[-PRE, -POST], bag_window_s=[-(PRE - MARGIN), -(POST + MARGIN)], sfreq_in=SF_IN, sfreq_out=SF_OUT,
                                            fir='firwin(257, 45 Hz, hamming) zero-phase', instances=N_INST, samples_per_instance=INST,
                                            detrend='linear per instance', normalisation='channel-wise z-score over the bag', dtype='float16',
                                            reference='average of channels not flagged bad', min_history_s=MIN_HIST),
                            recordings=[done[r] for r in recs if r in done])
            (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    ok = [r for r in done.values() if r['status'] == 'ok']
    print(f'finished: {len(ok)} ok, {len(done) - len(ok)} failed, {sum(r["n_bags"] for r in ok)} bags', flush=True)
