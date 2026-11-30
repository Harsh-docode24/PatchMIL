"""Jin input for revision v5: the audited v3 probe manifest and the v3 bag cache, reused unchanged.

Provenance (nothing is re-decided here; see RECONSTRUCTION_PROTOCOL.md, section "Jin input"):
  probes      revision_v3/manifests/probe_manifest_v3.csv: one row per actual probe (behaviour-log probe row, not
              a trial row carrying a previous answer), first-question onset t0 on the EEG clock, history of
              uninterrupted task EEG before t0, identity unit (26/27 grouped as one unit), binary label
              (on task = content answers {1,2}, mind wandering = {3,5}; {4,6} excluded).
  EEG         revision_v3/cache/bags_v3 (written by revision_v3/src/extract_bags.py from the raw BDF): 128 scalp
              channels, average reference over good channels, zero-phase FIR low-pass 45 Hz, 512 -> 128 Hz, the
              30 s from t0-31 s to t0-1 s, 15 non-overlapping 2-s instances, linear detrend per instance; probes
              are accepted only with >= 31.5 s of task EEG since the last questionnaire or block start before t0
              (the v2/v3 rule, kept for comparability), so a bag never contains a questionnaire, a block break or a
              separated epoch.  Within-block program stalls are NOT excluded by that rule (see below).  The
              per-channel SD in microvolts is stored next to the bag.
  v5 checks   manifests/jin_instances_v5.csv (src/jin_masks.py, label-blind): a probe whose window holds no task
              stimulus (an in-trial stall) is excluded; an instance overlapping a BAD_ptp mark of the group's ICA
              pipeline is masked; a bag without any unmasked instance is excluded.
  v5 bag      the last `n_inst` instances of the cached bag (the window ending 1 s before t0); every channel is
              z-scored over the UNMASKED instances of that window alone (the PDF's channel-wise trial z-score; no
              statistic from outside the bag or from masked instances); masked instances and channels flagged bad
              for the probe are zeroed and masked.
  coordinate  instance midpoints in seconds relative to t0 (-2 n_inst ... -2): identical for every probe, so
              the positional phase carries no block, session or clock time.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

V5 = Path(__file__).resolve().parents[1]
V3 = V5.parent / 'revision_v3'
BAGS, MANIFESTS = V3 / 'cache' / 'bags_v3', V3 / 'manifests'
CHANNELS, SFREQ, INST, CACHED_INST = 128, 128.0, 256, 15


def instance_time(n_inst):
    """Midpoint of each 2-s instance, seconds relative to the first-question onset t0 (bag ends at t0 - 1 s)."""
    return (-1.0 - 2.0 * n_inst + 2.0 * np.arange(n_inst) + 1.0).astype(np.float32)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


V5_INSTANCES = V5 / 'manifests' / 'jin_instances_v5.csv'


def load(n_inst=5, with_eeg=True, apply_v5_checks=True):
    """Probes of the binary analysis in manifest order (v5: minus the probes excluded by jin_masks.py).
    X: (probes, channels, n_inst * 256) float16, z-scored per channel over the unmasked instances of the bag;
    bad: (probes, channels) flags; instance_ok: (probes, n_inst)."""
    assert 1 <= n_inst <= CACHED_INST
    man = pd.read_csv(MANIFESTS / 'probe_manifest_v3.csv')
    use = man[man.in_binary_analysis].reset_index(drop=True)
    inst_ok = np.ones((len(use), n_inst), bool)
    if apply_v5_checks:
        assert n_inst == 5, 'the v5 instance masks are defined for the 10-s bag'
        chk = pd.read_csv(V5_INSTANCES).set_index('manifest_row').reindex(use.row)
        assert chk.index.notna().all() and chk.recording.notna().all(), 'instance table does not cover every probe'
        keep = chk.included.to_numpy(bool)
        inst_ok = chk[[f'inst{k}_ok' for k in range(5)]].to_numpy(bool)[keep]
        use = use[keep].reset_index(drop=True)
    n = len(use)
    X = np.empty((n, CHANNELS, n_inst * INST), np.float16) if with_eeg else None
    bad = np.empty((n, CHANNELS), bool)
    for file, g in use.groupby('bag_file', sort=False):
        rows = g.bag_row.to_numpy()
        at = g.index.to_numpy()
        bad[at] = np.load(BAGS / file.replace('_X.npy', '_bad.npy'))[rows]
        if with_eeg:
            x = np.asarray(np.load(BAGS / file, mmap_mode='r')[rows][:, :, -n_inst * INST:], np.float32)
            ok = np.repeat(inst_ok[at], INST, axis=1)[:, None, :]                   # (bags, 1, samples) valid samples
            cnt = ok.sum(axis=2, keepdims=True)
            mu = (x * ok).sum(axis=2, keepdims=True) / cnt
            sd = np.sqrt((((x - mu) * ok) ** 2).sum(axis=2, keepdims=True) / cnt)
            X[at] = np.where(ok, (x - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0)
    if with_eeg:
        X[bad] = 0
    recno = use.groupby('identity_unit').recording.transform(lambda s: pd.factorize(s)[0]).to_numpy()
    return dict(name='jin', X=X, bad=bad, instance_ok=inst_ok, time=instance_time(n_inst), n_inst=n_inst,
                sfreq=SFREQ, channels=CHANNELS, y=use.label.to_numpy(np.float32), unit=use.identity_unit.to_numpy(),
                identity=use.identity_unit.to_numpy(), task=use.task.to_numpy(), cell=(use.identity_unit + '/' + use.task).to_numpy(),
                recording=use.recording.to_numpy(), session=use.session.to_numpy(),
                block=(use.recording + '/' + use.block_number.astype(str)).to_numpy(), pos=use.position_in_block.to_numpy(),
                samepos=(use.identity_unit + '/' + use.task + '/' + use.position_in_block.astype(str)).to_numpy(),
                slot_block=(recno + 1) * 10 + use.block_rank_in_task.to_numpy(), item=use.row.to_numpy(), manifest_row=use.row.to_numpy(),
                n_bad=bad.sum(axis=1), n_valid=inst_ok.sum(axis=1), table=use)


def folds(units, k=6, seed=20261116):
    """The six outcome-blind identity-disjoint folds of v3 (same generator and seed): a seeded shuffle of the sorted
    identity units cut into k parts; fold f is assessed on part f, validated on part (f+1) mod k, trained on the rest."""
    u = np.array(sorted(set(units)))
    parts = np.array_split(np.random.default_rng(seed).permutation(u), k)
    return [dict(split=f'fold{f}', assessment=sorted(parts[f].tolist()), validation=sorted(parts[(f + 1) % k].tolist()),
                 train=sorted(x for j, p in enumerate(parts) if j not in (f, (f + 1) % k) for x in p.tolist())) for f in range(k)]


def split_index(ds, split):
    """Bag indices of the train / validation / assessment parts of a fold (by identity unit)."""
    idx = {k: np.flatnonzero(np.isin(ds['unit'], split[k])) for k in ('train', 'validation', 'assessment')}
    assert not (set(split['train']) & set(split['validation'])) and not (set(split['train']) & set(split['assessment'])) \
        and not (set(split['validation']) & set(split['assessment'])), 'identity leak between parts'
    return idx


def fingerprint():
    """Hashes of the inputs this loader reads (manifest, cache manifest)."""
    out = {'probe_manifest_v3.csv': sha256(MANIFESTS / 'probe_manifest_v3.csv'), 'bags_v3/manifest.json': sha256(BAGS / 'manifest.json'),
           'jin_instances_v5.csv': sha256(V5_INSTANCES) if V5_INSTANCES.exists() else None}
    cache = json.loads((BAGS / 'manifest.json').read_text())
    out['bags_v3 per-recording X.npy hashes (from its manifest)'] = hashlib.sha256(
        json.dumps({r['recording']: r.get('sha256', {}).get('X.npy') for r in cache['recordings']}, sort_keys=True).encode()).hexdigest()
    return out
