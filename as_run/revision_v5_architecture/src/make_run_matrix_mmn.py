"""Writes RUN_MATRIX_MMN.json, the frozen MMN part of the v5 comparison (RECONSTRUCTION_PROTOCOL.md, Part M)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_mmn as D                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]
jin = json.loads((V5 / 'RUN_MATRIX_JIN.json').read_text())
ds = D.load(with_eeg=False)
matrix = dict(
    version='v5', dataset='mmn', created=time.strftime('%Y-%m-%d %H:%M:%S'),
    conditions=jin['conditions'], seeds=jin['seeds'], fold_seed=20261117, splits=dict(mmn=D.folds(ds['unit'], k=6, seed=20261117)),
    input=dict(mmn=dict(instances=5, window_s_relative_to_target=[-8.0, 2.0], instance_midpoints_s=D.INSTANCE_TIME.tolist(), sampling_rate_hz=128,
                        samples_per_instance=256, patch_samples=16, channels=64, recordings='auditory as, ac, ascr (run 001), sub-01..sub-22',
                        cache='cache/mmn_bags_v5 (raw BDF 1024 Hz -> average reference over unflagged channels -> zero-phase FIR low-pass 45 Hz -> 128 Hz -> linear detrend per instance)',
                        normalisation='channel-wise z-score over the bag', bags=int(len(ds['y'])), change=int(ds['y'].sum()), participants=int(len(set(ds['unit']))))),
    target='binary: change after a run of exactly 9 (1) versus the 10th stimulus of a run of >= 11 (0); identical preceding sequence structure',
    loss='binary cross-entropy on the bag logit; every training participant carries the same total weight',
    schedule=dict(jin['schedule'], selection_note='centred 3-epoch running mean of the validation usual AUROC (inside participant x recording, >= 4 bags per class, '
                                                  'mean over recordings then participants); ties -> earliest; no finite value -> last epoch'),
    optim=jin['optim'], precision='float32', amp=False, eval_batch=32, fits=dict(per_condition=18, total=90),
    budget=dict(gpu_hours_cap=20, measured_seconds_per_epoch_shared_gpu=dict(A_full=11.2, E_eegnet=5.2)),
    failure_rule=jin['failure_rule'], stop_rule='exactly these 90 fits; nothing is added, removed or retuned after any MMN assessment result is seen')
(V5 / 'RUN_MATRIX_MMN.json').write_text(json.dumps(matrix, indent=1))
print(json.dumps({k: v for k, v in matrix.items() if k not in ('splits', 'optim')}, indent=1)[:1800])
