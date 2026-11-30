"""Diagnosis of the one MMN preflight P9 failure (B_mean, 300 steps: accuracy 0.844).  Same 64 fold-0 training bags,
same order rule; B_mean is trained for 1,200 steps with its curve logged, and (diagnostic only) once more on bags
whose four context instances are replaced by zeros, to see whether averaging the matched context with the target
instance is what slows it.  Weights are discarded; nothing here is used by any fit.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_mmn as D                      # noqa: E402
import patchmil_v5 as P                   # noqa: E402
import train_v5 as T                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]
dev = torch.device('cuda')
ds = D.load()
tr = D.split_index(ds, D.folds(ds['unit'])[0])['train']
rng = np.random.default_rng(0)
rows = np.concatenate([rng.choice(tr[ds['y'][tr] == c], 32, replace=False) for c in (0, 1)])
y = torch.from_numpy(ds['y'][rows]).to(dev)
lines = []
for variant in ('as frozen', 'context instances zeroed (diagnostic only)'):
    torch.manual_seed(0)
    m = P.build('B_mean', 64, 128).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
    orng = np.random.default_rng(0)
    curve = []
    for step in range(1200):
        m.train()
        sel = orng.choice(len(rows), 16, replace=False)
        x, inst, chan, tt = T.batch(ds, rows[sel], dev)
        if variant != 'as frozen':
            x = x.clone()
            x[:, :4] = 0
        loss = nn.functional.binary_cross_entropy_with_logits(m(x, inst, chan, tt), y[sel])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            m.eval()
            with torch.no_grad():
                outs = []
                for i in range(0, 64, 32):
                    x, inst, chan, tt = T.batch(ds, rows[i:i + 32], dev)
                    if variant != 'as frozen':
                        x = x.clone()
                        x[:, :4] = 0
                    outs.append(m(x, inst, chan, tt))
                lg = torch.cat(outs)
            curve.append((step + 1, round(float(nn.functional.binary_cross_entropy_with_logits(lg, y)), 3), round(float(((lg > 0).float() == y).float().mean()), 3)))
    lines.append(f'B_mean, {variant}: (step, loss, accuracy) every 100 steps: {curve}')
    print(lines[-1], flush=True)
(V5 / 'logs' / 'preflight_mmn_meanpool.txt').write_text('\n'.join(lines) + '\n')
