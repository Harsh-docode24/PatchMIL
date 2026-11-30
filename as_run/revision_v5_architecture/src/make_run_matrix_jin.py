"""Writes RUN_MATRIX_JIN.json, the frozen Jin part of the v5 comparison (RECONSTRUCTION_PROTOCOL.md, Part J).
Run once, before any Jin fit:  python src/make_run_matrix_jin.py"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_jin as D                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]
ds = D.load(with_eeg=False)
folds = D.folds(ds['unit'], k=6, seed=20261116)
matrix = dict(
    version='v5', dataset='jin', created=time.strftime('%Y-%m-%d %H:%M:%S'),
    conditions=['A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet'], seeds=[0, 1, 2], fold_seed=20261116,
    splits=dict(jin=folds),
    input=dict(jin=dict(instances=5, window_s_relative_to_t0=[-11.0, -1.0], instance_midpoints_s=D.instance_time(5).tolist(), sampling_rate_hz=128,
                        samples_per_instance=256, patch_samples=16, channels=128,
                        cache='revision_v3/cache/bags_v3 (raw BDF -> average reference over unflagged channels -> zero-phase FIR low-pass 45 Hz -> 128 Hz -> linear detrend per instance)',
                        normalisation='channel-wise z-score over the unmasked instances of the bag only', flagged_channels='zeroed and masked (v2 per-probe flags)',
                        instance_masks='BAD_ptp marks of the group ICA pipeline (manifests/jin_instances_v5.csv)', exclusions='no task stimulus in the window (1); every instance masked (7)',
                        probes=int(len(ds['y'])), mind_wandering=int(ds['y'].sum()), identity_units=int(len(set(ds['unit']))))),
    target='binary: on task = content answers {1,2} (0), mind wandering = {3,5} (1); {4,6} excluded',
    loss='binary cross-entropy on the bag logit; every training identity unit carries the same total weight',
    schedule=dict(max_epochs=40, early_stopping=None, selection_rule='smoothed_validation_usual_auroc', first_eligible_epoch=6,
                  train_fit_epochs=[5, 10, 20, 30, 40],
                  selection_note='centred 3-epoch running mean of the validation usual AUROC (inside identity unit x task, >= 4 bags per class, mean over tasks then units); ties -> earliest; no finite value -> last epoch'),
    optim=dict(patchmil=dict(optimizer='adamw', lr=5e-4, weight_decay=1e-4, microbatch=16, accumulate=1),
               eegnet=dict(optimizer='adam', lr=1e-3, weight_decay=0.0, microbatch=16, accumulate=1)),
    precision='float32', amp=False, eval_batch=32,
    fits=dict(per_condition=18, total=90),
    budget=dict(gpu_hours_cap=30, measured_seconds_per_epoch=dict(patchmil_family=20.8, eegnet=11.1, validation_inference_400_bags=1.4)),
    failure_rule='a failed fit is recorded and tried once more without change; a second failure is final and the comparison is reported as incomplete; '
                 'only an out-of-memory failure may be met by halving the microbatch and doubling accumulation (effective batch 16), recorded',
    stop_rule='exactly these 90 fits; nothing is added, removed or retuned after any Jin assessment result is seen')
(V5 / 'RUN_MATRIX_JIN.json').write_text(json.dumps(matrix, indent=1))
print(json.dumps({k: v for k, v in matrix.items() if k != 'splits'}, indent=1)[:3000])
