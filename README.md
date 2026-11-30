# PatchMIL

Code for **"PatchMIL: Patch-Resolved Multiple-Instance Learning for EEG with Phase-Aware Segment Attention"**.

PatchMIL is a hierarchical multiple-instance model for EEG. Inside each two-second segment, the encoder lets all
electrodes attend to one another at every 125-ms patch before pooling the segment into one vector. Across the
segments of a ten-second bag, the aggregator relates these vectors through attention that is rotated by segment
time, at a shared rate and head-specific learned rates, and gated by content.

## Start here

| File | What it is |
|---|---|
| `commented/revision_v5_architecture/src/patchmil_v5.py` | The model, with every step explained and tied to the equations of the paper |
| `demo_patchmil.py` | Demonstration on random input: tensor shapes of Fig. 1, parameter counts, and the effect of segment time |
| `verify_same_code.py` | Checks that the commented code is the same program as the code that produced the paper's results |

```bash
pip install torch            # the demo and the model tests need only PyTorch
python demo_patchmil.py
python verify_same_code.py
cd commented/revision_v5_architecture && python tests/test_patchmil_v5.py
```

## Two editions of the same code

- `as_run/` holds byte-identical copies of the files that produced every fit and score of the paper. Each of the
  180 fits stored the SHA-256 of the model, training and data modules it ran with, so these files are left untouched.
  Their header comments use the project's earlier wording.
- `commented/` holds the core files with research-level comments and docstrings. Only comments and docstrings
  differ; `verify_same_code.py` compares the syntax trees of both editions to show this.

## From the paper to the code

| Paper | Code (same path in `commented/` and `as_run/`) |
|---|---|
| Sec. II-A, Eqs. (1)–(4): patch embedding, temporal mixing, electrode attention at each patch, pooling | `revision_v5_architecture/src/patchmil_v5.py`: `TemporalMix`, `PaperPatchEncoder` |
| Sec. II-B, Eqs. (5)–(9): rotary phase of segment time, attention, content gate, feed-forward | `patchmil_v5.py`: `DualPhaseRelation` |
| Compared models A–E (mean pooling, gated attention pooling, phase ablation, EEGNet) | `patchmil_v5.py`: `PatchMIL`, `EEGNetBag`, `CONDITIONS`, `build` |
| Sec. III: training and checkpoint selection, Eq. (10) | `revision_v5_architecture/src/train_v5.py` |
| Sec. III: Deviant data (bags, labels, exclusions, normalisation) | `revision_v5_architecture/src/mmn_bags.py`, `data_mmn.py` |
| Sec. III: Mind wandering data (bags, masks, exclusions) | `revision_v3/src/extract_bags.py`, `revision_v5_architecture/src/jin_masks.py`, `data_jin.py` |
| Sec. III: usual AUROC (Eq. 11), contrasts, descriptive intervals; Table I | `revision_v5_architecture/src/evaluate_v5.py` |
| Sec. III: controls | `revision_v5_architecture/src/controls_v5.py` |
| Sec. III: mirror-balanced score T | `revision_v3/src/scoring.py`, `Jin_gap_check/clock_proof.py` |
| Model tests (random inputs) | `revision_v5_architecture/tests/test_patchmil_v5.py` |

In file and function names the Deviant data are called `mmn` and the Mind wandering data `jin`.

## Data

The EEG recordings are not included. The Mind wandering data are those of Jin et al. (2019); the Deviant data come
from an unpublished study. The scripts that build the bags contain the folder paths used on the authors' machine;
change them to your own copy of the data.

Versions used: Python 3.12, PyTorch 2.7.1, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, MNE 1.12.1
(`requirements.txt`).

## Note on how the code was written

The implementation, its comments and the analyses were produced with an AI assistant (Claude, Anthropic) working
from the authors' design of the architecture, as stated in the paper's acknowledgment.
