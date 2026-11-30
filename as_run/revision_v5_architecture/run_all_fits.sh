#!/bin/bash
# Runs the frozen v5 matrices one after the other (RECONSTRUCTION_PROTOCOL.md, Addendum 1): MMN, then Jin.
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" src/train_v5.py --dataset mmn > logs/train_mmn.log 2>&1
"$PY" src/train_v5.py --dataset jin > logs/train_jin.log 2>&1
