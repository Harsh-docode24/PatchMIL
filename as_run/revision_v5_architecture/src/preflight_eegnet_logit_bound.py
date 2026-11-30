"""Diagnosis of the EEGNet overfit-diagnostic loss floor (preflight_jin P9): the reference implementation's max-norm
constraint (classifier weight norm <= 0.25) bounds |logit| <= 0.25 * ||z|| + |b|, so the loss of perfectly separated
bags cannot reach 0.  Same 64 fold-0 training bags, same steps and order as P9; the constrained run is condition E
as frozen; the unconstrained run exists only to confirm the cause (never used for any fit).  Weights are discarded.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_jin as D                      # noqa: E402
import patchmil_v5 as P                   # noqa: E402
import train_v5 as T                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]
dev = torch.device('cuda')
ds = D.load(n_inst=5)
idx = D.split_index(ds, D.folds(ds['unit'])[0])
tr = idx['train']
rng = np.random.default_rng(0)
rows = np.concatenate([rng.choice(tr[ds['y'][tr] == c], 32, replace=False) for c in (0, 1)])
y = torch.from_numpy(ds['y'][rows]).to(dev)
lines = []
for constrained in (True, False):
    torch.manual_seed(0)
    m = P.build('E_eegnet', 128, 128).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    order_rng = np.random.default_rng(0)
    for step in range(300):
        m.train()
        sel = order_rng.choice(len(rows), 16, replace=False)
        loss = nn.functional.binary_cross_entropy_with_logits(m(*T.batch(ds, rows[sel], dev)), y[sel])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if constrained:
            m.apply_max_norm()
    m.eval()
    with torch.no_grad():
        x, inst, chan, tt = T.batch(ds, rows, dev)
        b, n, c, t = x.shape
        z = m.encoder((x * chan[:, None, :, None]).reshape(b * n, c, t)).reshape(b, n, -1).mean(1)
        logit = m.classifier(z).squeeze(-1)
    full = float(nn.functional.binary_cross_entropy_with_logits(logit, y))
    acc = float(((logit > 0).float() == y).float().mean())
    wn = float(m.classifier.weight.norm())
    bound = float(wn * z.norm(dim=1).max() + m.classifier.bias.abs())
    lines.append(f'{"max-norm 0.25 (condition E as frozen)" if constrained else "no max-norm (diagnostic only)":38s} loss {full:.4f}  accuracy {acc:.3f}  '
                 f'classifier weight norm {wn:.3f}  |logit| max {float(logit.abs().max()):.2f}  bound 0.25*max||z||+|b| {bound:.2f}')
txt = '\n'.join(lines)
print(txt)
(V5 / 'logs' / 'preflight_eegnet_logit_bound.txt').write_text(txt + '\n')
