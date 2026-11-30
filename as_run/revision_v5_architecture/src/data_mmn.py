"""MMN input for revision v5: the bags written by src/mmn_bags.py (RECONSTRUCTION_PROTOCOL.md, Part M).

Bag: the 10 s [t - 8, t + 2) s around a target stimulus at t (five 2-s instances; the target starts the last one).
Label 1 = the target is a change after a run of exactly 9 stimuli; label 0 = the target is the 10th stimulus of a run
of at least 11.  Instance coordinates: midpoints -7, -5, -3, -1, +1 s relative to the target, identical for every bag.
Every channel is z-scored over the bag (the PDF's channel-wise trial z-score); channels flagged for the recording are
zeroed and masked.  Independent unit: the participant.  Cell for the usual AUROC: participant x recording (as, ac, ascr).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

V5 = Path(__file__).resolve().parents[1]
CACHE = V5 / 'cache' / 'mmn_bags_v5'
MANIFEST = V5 / 'manifests' / 'mmn_bags_v5.csv'
CHANNELS, SFREQ, INST, N_INST = 64, 128.0, 256, 5
INSTANCE_TIME = np.array([-7.0, -5.0, -3.0, -1.0, 1.0], np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(with_eeg=True):
    man = pd.read_csv(MANIFEST)
    n = len(man)
    X = np.empty((n, CHANNELS, N_INST * INST), np.float16) if with_eeg else None
    bad = np.empty((n, CHANNELS), bool)
    for (person, task), g in man.groupby(['person', 'task'], sort=False):
        stem = f'{person}_{task}'
        at = g.index.to_numpy()
        bad[at] = np.load(CACHE / f'{stem}_bad.npy')[None, :]
        if with_eeg:
            X[at] = np.load(CACHE / f'{stem}_X.npy', mmap_mode='r')[g.bag_row.to_numpy()]
    if with_eeg:
        X[bad] = 0
    return dict(name='mmn', X=X, bad=bad, instance_ok=np.ones((n, N_INST), bool), time=INSTANCE_TIME, n_inst=N_INST, sfreq=SFREQ, channels=CHANNELS,
                y=man.label.to_numpy(np.float32), unit=man.person.to_numpy(), identity=man.person.to_numpy(), task=man.task.to_numpy(),
                cell=(man.person + '/' + man.task).to_numpy(), recording=(man.person + '_' + man.task).to_numpy(), item=man.bag_id.to_numpy(),
                target_time_s=man.t.to_numpy(), n_bad=bad.sum(axis=1), n_valid=np.full(n, N_INST), table=man)


def folds(units, k=6, seed=20261117):
    """Outcome-blind participant-disjoint folds: a seeded shuffle of the sorted participants cut into k parts; fold f is
    assessed on part f, validated on part (f+1) mod k and trained on the rest (the Jin construction, its own seed)."""
    u = np.array(sorted(set(units)))
    parts = np.array_split(np.random.default_rng(seed).permutation(u), k)
    return [dict(split=f'fold{f}', assessment=sorted(parts[f].tolist()), validation=sorted(parts[(f + 1) % k].tolist()),
                 train=sorted(x for j, p in enumerate(parts) if j not in (f, (f + 1) % k) for x in p.tolist())) for f in range(k)]


def split_index(ds, split):
    idx = {k: np.flatnonzero(np.isin(ds['unit'], split[k])) for k in ('train', 'validation', 'assessment')}
    assert not (set(split['train']) & set(split['validation'])) and not (set(split['train']) & set(split['assessment'])) \
        and not (set(split['validation']) & set(split['assessment'])), 'participant leak between parts'
    return idx


def fingerprint():
    return {'mmn_bags_v5.csv': sha256(MANIFEST), 'cache manifest.json': sha256(CACHE / 'manifest.json'),
            'per-recording X.npy hashes': hashlib.sha256(json.dumps({r['person'] + '_' + r['task']: r.get('sha256_X')
                                                                      for r in json.loads((CACHE / 'manifest.json').read_text())['recordings']},
                                                                     sort_keys=True).encode()).hexdigest()}
