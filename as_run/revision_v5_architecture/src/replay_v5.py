"""Checkpoint replay (brief, section 10): every saved checkpoint is loaded into a freshly built network and run on its
assessment bags from the local EEG arrays; the logits must equal the saved predictions (tolerance 1e-4, float32).

Run:  python src/replay_v5.py jin|mmn   ->  results/<dataset>_replay.csv, results/<dataset>_replay.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patchmil_v5 as P                   # noqa: E402
import train_v5 as T                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]


def main(dataset):
    cfg = json.loads((V5 / f'RUN_MATRIX_{dataset.upper()}.json').read_text())
    ds, splits, split_index = T.load_dataset(dataset, cfg)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pos = pd.Series(np.arange(len(ds['item'])), index=ds['item'])
    rows = []
    for cond in cfg['conditions']:
        for seed in cfg['seeds']:
            for sp in splits:
                d = V5 / 'runs' / dataset / cond / f"{sp['split']}_seed{seed}"
                if not (d / 'checkpoint.pt').exists():
                    rows.append(dict(condition=cond, split=sp['split'], seed=seed, status='missing'))
                    continue
                ck = torch.load(d / 'checkpoint.pt', map_location=dev)
                m = P.build(cond, channels=ds['channels'], sfreq=ds['sfreq']).to(dev)
                m.load_state_dict(ck['state'])
                p = pd.read_csv(d / 'predictions.csv', float_precision='round_trip')
                p = p[p.split == 'assessment']
                idx = pos.reindex(p.item).to_numpy()
                assert set(ds['unit'][idx]) <= set(sp['assessment'])
                new = T.predict(m, ds, idx, dev, cfg)
                diff = float(np.abs(new - p.logit.to_numpy()).max())
                rows.append(dict(condition=cond, split=sp['split'], seed=seed, status='ok' if diff <= 1e-4 else 'MISMATCH', max_abs_difference=diff,
                                 checkpoint_epoch=ck.get('epoch'), n_assessment=len(idx)))
    tab = pd.DataFrame(rows)
    tab.to_csv(V5 / 'results' / f'{dataset}_replay.csv', index=False)
    msg = f'{dataset}: {int((tab.status == "ok").sum())} of {len(tab)} checkpoints replayed within 1e-4 (max |difference| {tab.max_abs_difference.max():.2e}); ' \
          f'{int((tab.status == "MISMATCH").sum())} mismatches, {int((tab.status == "missing").sum())} missing'
    (V5 / 'results' / f'{dataset}_replay.txt').write_text(msg + '\n')
    print(msg)


if __name__ == '__main__':
    main(sys.argv[1])
