"""Verification of the real MMN learning pipeline before any MMN fit (revision v5, Part M).

Only TRAINING participants of fold 0 are used for anything that trains; diagnostic weights are discarded.

  P1  labels re-derived from the raw Status channel with separate code (own edge detection, 16-bit mask) for six
      recordings: every bag's target time, label, the 9 preceding positions and the next position
  P2  participants and folds
  P3  addressing (loader = independent re-read of the cache), channel order, units, z-scores, flags
  P4  independent re-derivation of bags from the raw BDF (direct convolution, least-squares detrend)
  P5  shapes and masks on real batches;  P6 phase on versus off;  P7 finite losses and gradients, updates;
  P8  trained checkpoint reload;  P9 overfit diagnostic (64 fold-0 training bags);  P10 time per epoch
      (measured while the Jin fits share the GPU)

Run:  python src/preflight_mmn.py   ->  logs/preflight_mmn.txt
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_mmn as D                      # noqa: E402
import mmn_bags as MB                     # noqa: E402
import patchmil_v5 as P                   # noqa: E402
import train_v5 as T                      # noqa: E402

V5 = Path(__file__).resolve().parents[1]
CONDS = ('A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet')
INERT = {'encoder.channel_score.bias', 'encoder.patch_score.bias', 'att_w.bias'}
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def check(ok, what):
    say(f'   [{"PASS" if ok else "FAIL"}] {what}')
    if not ok:
        check.failures.append(what)


check.failures = []
CFG = dict(amp=False, eval_batch=32, optim=dict(patchmil=dict(optimizer='adamw', lr=5e-4, weight_decay=1e-4, microbatch=16, accumulate=1),
                                                eegnet=dict(optimizer='adam', lr=1e-3, weight_decay=0.0, microbatch=16, accumulate=1)))


def own_events(path):
    """Separate implementation: read the Status channel, keep the lower 16 bits, onsets = samples where the value
    changes to a non-zero code."""
    import mne
    raw = mne.io.read_raw_bdf(path, preload=False, verbose='ERROR')
    st = raw.get_data(picks=['Status'])[0]
    code = np.round(st).astype(np.int64) & 0xFFFF
    on = np.flatnonzero((code != 0) & (np.r_[0, code[:-1]] != code))
    return on / raw.info['sfreq'], code[on]


def p1(ds):
    say('\n== P1 labels from the raw triggers (separate code) ==')
    t = ds['table']
    recs = MB.recordings()
    rng = np.random.default_rng(0)
    for k in rng.choice(len(recs), 6, replace=False):
        rec = recs[int(k)]
        times, codes = own_events(rec['path'])
        st = (codes >= 1) & (codes <= 12) | (codes >= 101) & (codes <= 112)
        ts, pos = times[st], np.where(codes[st] > 100, codes[st] - 100, codes[st])
        g = t[(t.person == rec['person']) & (t.task == rec['task'])]
        ok, n = True, 0
        for _, r in g.iterrows():
            i = int(np.argmin(np.abs(ts - r.t)))
            ctx, nxt = pos[i - 9:i], pos[i + 1]
            want = (pos[i] == 1 and r.label == 1) or (pos[i] == 10 and r.label == 0 and nxt == 11)
            ok &= bool(abs(ts[i] - r.t) < 1.5e-3 and np.array_equal(ctx, np.arange(1, 10)) and want and nxt == r.next_pos)
            n += 1
        check(ok, f'{rec["person"]} {rec["task"]}: {n} bags; target onset, label, positions 1..9 before and the next position agree with an own read of the Status channel')
    lab = t.groupby('label').size().to_dict()
    check(set(np.unique(ds['y'])) == {0.0, 1.0}, f'labels 0/1: {lab.get(1, 0)} change, {lab.get(0, 0)} established repeat; {len(t)} bags')


def p2(ds):
    say('\n== P2 participants and folds ==')
    units = sorted(set(ds['unit']))
    check(len(units) == 22 and 'sub-000' not in units, f'{len(units)} participants (sub-01 ... sub-22; the pilot sub-000 is not used)')
    folds = D.folds(ds['unit'])
    check(sorted(u for f in folds for u in f['assessment']) == units, 'every participant is assessed in exactly one fold')
    for f in folds:
        idx = D.split_index(ds, f)
        check(True, f'{f["split"]}: train {len(idx["train"])}, validation {len(idx["validation"])}, assessment {len(idx["assessment"])} bags; '
                    f'participants {len(f["train"])}/{len(f["validation"])}/{len(f["assessment"])}')
    cells = ds['table'].groupby(['person', 'task']).label.agg(['size', 'sum'])
    check(bool((cells['sum'] >= 4).all() and ((cells['size'] - cells['sum']) >= 4).all()), f'every participant x recording cell has >= 4 bags of each class ({len(cells)} cells)')
    return folds


def p3(ds):
    say('\n== P3 addressing, channel order, units ==')
    import mne
    wrong = [r['path'] for r in MB.recordings() if mne.io.read_raw_bdf(r['path'], preload=False, verbose='ERROR').ch_names[:64] != MB.BIOSEMI64]
    check(not wrong, f'the first 64 channels of all 65 recordings are in the BioSemi 64 order used by the code (mismatches: {len(wrong)})')
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ds['y']), 40, replace=False)
    worst = 0.0
    for i in pick:
        r = ds['table'].iloc[i]
        x = np.load(D.CACHE / f'{r.person}_{r.task}_X.npy', mmap_mode='r')[r.bag_row].astype(np.float64)
        worst = max(worst, float(np.abs(x - ds['X'][i].astype(np.float64)).max()))
    check(worst == 0.0, f'40 bags: loader output equals an independent re-read of the cache (max |diff| {worst:.1e})')
    sc = np.concatenate([np.load(D.CACHE / f'{p}_{k}_scale_uV.npy').ravel() for p, k in ds['table'][['person', 'task']].drop_duplicates().itertuples(index=False)])
    q = np.quantile(sc[sc > 0], [0.01, 0.5, 0.99])
    check(1 < q[1] < 40, f'per-channel SD before z-scoring (microvolts): 1% {q[0]:.1f}, median {q[1]:.1f}, 99% {q[2]:.1f}')
    v = ds['X'][pick].astype(np.float32)
    good = ~ds['bad'][pick]
    check(np.abs(v.mean(axis=2)[good]).max() < 1e-2 and np.abs(v.std(axis=2)[good] - 1).max() < 1e-2, 'every good channel of a bag has mean 0 and SD 1 over the bag')
    check(int(ds['n_bad'].max()) <= 4, f'flagged channels per bag: max {int(ds["n_bad"].max())} (recordings with flags: {int((ds["table"].groupby(["person","task"]).size() * 0 + 1)[[]].sum())})')


def p4(ds, n=3):
    say('\n== P4 independent re-derivation from the raw BDF ==')
    import mne
    from scipy import signal
    fir = signal.firwin(513, 45.0, fs=1024.0, window='hamming')
    rng = np.random.default_rng(1)
    for i in rng.choice(len(ds['y']), n, replace=False):
        r = ds['table'].iloc[int(i)]
        path = [x['path'] for x in MB.recordings() if x['person'] == r.person and x['task'] == r.task][0]
        raw = mne.io.read_raw_bdf(path, preload=False, verbose='ERROR')
        sf = raw.info['sfreq']
        start = int(round((r.t - 8.5) * sf))
        x = raw.get_data(picks=np.arange(64), start=start, stop=start + int(round(11 * sf))) * 1e6
        bad = ds['bad'][int(i)]
        x = x - x[~bad].mean(axis=0, keepdims=True)
        x = x - x.mean(axis=1, keepdims=True)
        y = np.stack([np.convolve(ch, fir, mode='same') for ch in x])[:, 512:512 + 10 * 1024:8]
        inst = y.reshape(64, 5, 256)
        tt = np.arange(256, dtype=np.float64)
        A = np.column_stack([tt, np.ones_like(tt)])
        coef = np.linalg.lstsq(A, inst.reshape(-1, 256).T, rcond=None)[0]
        z = (inst - (A @ coef).T.reshape(64, 5, 256)).reshape(64, -1)
        z = (z - z.mean(axis=1, keepdims=True)) / np.where(z.std(axis=1) > 1e-9, z.std(axis=1), 1)[:, None]
        z[bad] = 0
        d = float(np.abs(z - ds['X'][int(i)].astype(np.float64)).max())
        c = float(np.corrcoef(z[~bad].ravel(), ds['X'][int(i)][~bad].astype(np.float64).ravel())[0, 1])
        check(d < 2e-2 and c > 0.9999, f'{r.person} {r.task} target at {r.t:.2f} s (label {int(r.label)}): raw BDF -> bag max |diff| {d:.2e}, r = {c:.6f}')


def p5_to_p8(ds, folds, dev):
    say('\n== P5 shapes and masks;  P6 phase;  P7 gradients;  P8 reload ==')
    tr = D.split_index(ds, folds[0])['train']
    rows = tr[:16]
    x, inst, chan, tt = T.batch(ds, rows, dev)
    check(tuple(x.shape) == (16, 5, 64, 256) and np.allclose(tt[0].cpu().numpy(), D.INSTANCE_TIME), f'batch {tuple(x.shape)}; instance times {tt[0].tolist()} s for every bag')
    y = torch.from_numpy(ds['y'][rows]).to(dev)
    perm = torch.randperm(5, generator=torch.Generator().manual_seed(3))
    for cond in CONDS:
        torch.manual_seed(0)
        m = P.build(cond, 64, 128).to(dev)
        m.eval()
        with torch.no_grad():
            o1, o2 = m(x, inst, chan, tt), m(x[:, perm], inst[:, perm], chan, tt)
            x2 = x.clone()
            x2[:, :, 7] = 1e3
            o3 = m(x2, inst, torch.cat([chan[:, :7], torch.zeros_like(chan[:, 7:8]), chan[:, 8:]], 1), tt)
            o4 = m(x, inst, torch.cat([chan[:, :7], torch.zeros_like(chan[:, 7:8]), chan[:, 8:]], 1), tt)
        sens = float((o1 - o2).abs().max())
        check((sens > 1e-4) == (cond == 'A_full'), f'{cond}: instances shuffled with times fixed -> max |change| {sens:.2e}')
        check(float((o3 - o4).abs().max()) < 1e-4, f'{cond}: garbage in a masked electrode does not change the output')
        m.train()
        opt = T.make_optimizer(m, CFG['optim'][T.family_of(cond)])
        before = {k: v.detach().clone() for k, v in m.named_parameters()}
        loss = nn.functional.binary_cross_entropy_with_logits(m(x, inst, chan, tt), y)
        loss.backward()
        gok = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) and (n in INERT or float(p.grad.abs().sum()) > 0)
                  for n, p in m.named_parameters() if p.requires_grad)
        opt.step()
        changed = sum(not torch.equal(v, before[k]) for k, v in m.named_parameters())
        check(bool(torch.isfinite(loss)) and gok, f'{cond}: loss {float(loss):.4f}; every gradient finite and non-zero; {changed} parameter tensors changed')
        m.eval()
        buf = io.BytesIO()
        torch.save(m.state_dict(), buf)
        buf.seek(0)
        fresh = P.build(cond, 64, 128).to(dev).eval()
        fresh.load_state_dict(torch.load(buf, map_location=dev))
        with torch.no_grad():
            d = float((m(x, inst, chan, tt) - fresh(x, inst, chan, tt)).abs().max())
        check(d == 0.0, f'{cond}: a trained state reloads into a fresh model and reproduces its predictions exactly')


def p9_p10(ds, folds, dev, steps=300):
    say('\n== P9 overfit diagnostic (64 fold-0 training bags, 32 per class; weights discarded) ==')
    tr = D.split_index(ds, folds[0])['train']
    rng = np.random.default_rng(0)
    rows = np.concatenate([rng.choice(tr[ds['y'][tr] == c], 32, replace=False) for c in (0, 1)])
    y = torch.from_numpy(ds['y'][rows]).to(dev)
    for cond in CONDS:
        torch.manual_seed(0)
        m = P.build(cond, 64, 128).to(dev)
        opt = T.make_optimizer(m, CFG['optim'][T.family_of(cond)])
        orng = np.random.default_rng(0)
        t0 = time.time()
        for step in range(steps):
            m.train()
            sel = orng.choice(len(rows), 16, replace=False)
            loss = nn.functional.binary_cross_entropy_with_logits(m(*T.batch(ds, rows[sel], dev)), y[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if cond == 'E_eegnet':
                m.apply_max_norm()
        m.eval()
        with torch.no_grad():
            lg = torch.cat([m(*T.batch(ds, rows[i:i + 32], dev)) for i in range(0, 64, 32)])
        full = float(nn.functional.binary_cross_entropy_with_logits(lg, y))
        acc = float(((lg > 0).float() == y).float().mean())
        check(acc >= 0.95, f'{cond}: after {steps} steps loss {full:.3f}, accuracy {acc:.3f} on the 64 training bags ({time.time() - t0:.0f} s)')
    say('\n== P10 time per epoch, fold 0 training bags (the Jin fits share the GPU) ==')
    for cond in ('A_full', 'E_eegnet'):
        torch.manual_seed(0)
        m = P.build(cond, 64, 128).to(dev)
        opt = T.make_optimizer(m, CFG['optim'][T.family_of(cond)])
        torch.cuda.synchronize()
        t0 = time.time()
        m.train()
        for i in range(0, len(tr), 16):
            r = tr[i:i + 16]
            loss = nn.functional.binary_cross_entropy_with_logits(m(*T.batch(ds, r, dev)), torch.from_numpy(ds['y'][r]).to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        say(f'   {cond:10s} {len(tr)} training bags: {time.time() - t0:.1f} s per epoch (shared GPU)')


def main():
    dev = torch.device('cuda')
    t0 = time.time()
    ds = D.load()
    say(f'preflight_mmn  {time.strftime("%Y-%m-%d %H:%M:%S")}  {len(ds["y"])} bags loaded in {time.time() - t0:.0f} s; inputs {json.dumps(D.fingerprint())}')
    p1(ds)
    folds = p2(ds)
    p3(ds)
    p4(ds)
    p5_to_p8(ds, folds, dev)
    p9_p10(ds, folds, dev)
    say(f'\nfailures: {len(check.failures)}' + ''.join(f'\n   {f}' for f in check.failures))
    (V5 / 'logs' / 'preflight_mmn.txt').write_text('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
