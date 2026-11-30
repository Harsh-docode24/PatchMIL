"""Shape trace of the v5 reconstruction (src/patchmil_v5.py) for ARCHITECTURE_FIDELITY.md.  Random inputs only.

For each dataset configuration and each condition of the frozen matrix (A-E), a random bag batch is passed through
the network and the output shape of every relevant submodule is recorded with forward hooks.  Configurations: Jin and
MMN (electrodes, sampling rate, instances and instance times read from the frozen run matrices), and, for reference
only, the electrode counts and sampling rates the PDF states for its own datasets (no data of those datasets is read).
A1 is not part of v5 (RECONSTRUCTION_PROTOCOL.md, Addendum 2).

Run:  python src/trace_shapes.py  ->  audit/shape_trace_v5.json, audit/shape_trace_v5.txt
"""
import json
import sys
from pathlib import Path

import torch

V5 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V5 / 'src'))
import patchmil_v5 as P  # noqa: E402

def matrix_config(name):
    """Input shape of a dataset as frozen in its run matrix."""
    inp = json.loads((V5 / f'RUN_MATRIX_{name.upper()}.json').read_text())['input'][name]
    return dict(channels=inp['channels'], sfreq=inp['sampling_rate_hz'], instances=inp['instances'], times=inp['instance_midpoints_s'])


CONFIGS = {'Jin': matrix_config('jin'), 'MMN': matrix_config('mmn')}
CONFIGS['PDF setting, 14 electrodes at 128 Hz (no data)'] = dict(channels=14, sfreq=128, instances=7)
CONFIGS['PDF setting, 62 electrodes at 200 Hz (no data)'] = dict(channels=62, sfreq=200, instances=7)


def trace(condition, cfg, bags=2):
    torch.manual_seed(0)
    model = P.build(condition, channels=cfg['channels'], sfreq=cfg['sfreq']).eval()
    rows = []

    def hook(name):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            i = inp[0] if isinstance(inp, tuple) and len(inp) else None
            rows.append(dict(module=name, input=list(i.shape) if torch.is_tensor(i) else None, output=list(o.shape)))
        return f

    named = []
    if isinstance(model, P.PatchMIL):
        enc = model.encoder
        named += [('encoder.patch (strided Conv1d, each electrode)', enc.patch)]
        named += [(f'encoder.mix[{k}] (temporal patch mixing)', blk) for k, blk in enumerate(enc.mix)]
        named += [('encoder.spatial (electrode relation per patch)', enc.spatial), ('encoder.channel_score (electrode evidence)', enc.channel_score),
                  ('encoder.patch_score (patch weights)', enc.patch_score), ('encoder.norm (segment embedding z_i)', enc.norm)]
        if model.aggregator == 'relation':
            named += [(f'relations[{k}] (gated dual-phase relation block)', r) for k, r in enumerate(model.relations)]
        if model.aggregator == 'attention':
            named += [('att_w (gated attention score)', model.att_w)]
    else:
        named += [('encoder.block1 (temporal + depthwise spatial conv)', model.encoder.block1), ('encoder.block2 (separable conv)', model.encoder.block2)]
    named += [('classifier (linear)', model.classifier)]
    handles = [m.register_forward_hook(hook(n)) for n, m in named]
    n, c = cfg['instances'], cfg['channels']
    t = 2 * cfg['sfreq']
    x = torch.randn(bags, n, c, t)
    if 'times' in cfg:      # the dataset's instance midpoints (s); shapes do not depend on them
        tt = torch.tensor(cfg['times'], dtype=torch.float32)[None].expand(bags, -1)
    else:                   # PDF settings: placeholder coordinates 1, 3, 5, ... s
        tt = (1.0 + 2.0 * torch.arange(n, dtype=torch.float32))[None].expand(bags, -1)
    with torch.no_grad():
        logit = model(x, torch.ones(bags, n, dtype=torch.bool), torch.ones(bags, c, dtype=torch.bool), tt)
    for h in handles:
        h.remove()
    return dict(condition=condition, input=[bags, n, c, t], logit=list(logit.shape), modules=rows, trainable_parameters=P.count_parameters(model))


if __name__ == '__main__':
    out, lines = {}, []
    for name, cfg in CONFIGS.items():
        out[name] = {}
        for cond in ('A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet'):
            r = trace(cond, cfg)
            out[name][cond] = r
            lines.append(f'== {name} / {cond}: input (bags, instances, electrodes, samples) = {r["input"]}; {r["trainable_parameters"]:,d} trainable parameters')
            for m in r['modules']:
                lines.append(f'   {m["module"]:52s} in {m["input"]} -> out {m["output"]}')
            lines.append(f'   bag logit {r["logit"]}')
    (V5 / 'audit').mkdir(exist_ok=True)
    (V5 / 'audit' / 'shape_trace_v5.json').write_text(json.dumps(out, indent=1))
    (V5 / 'audit' / 'shape_trace_v5.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
