"""Training of the frozen v5 matrix (RUN_MATRIX.json).  Resumable: a finished fit is never repeated; a failed fit
is recorded in the ledger with its error, tried once more without any change, and a second failure is final.

Run:  python src/train_v5.py --dataset jin                  every fit of RUN_MATRIX_JIN.json that is not complete
      python src/train_v5.py --dataset mmn                  every fit of RUN_MATRIX_MMN.json that is not complete
      python src/train_v5.py --dataset jin --only A_full --splits fold0 --seeds 0

Every fit writes into runs/<dataset>/<condition>/<split>_seed<seed>/:
  history.csv       per epoch: training loss (unit-weighted, train mode), median gradient norm, validation NLL,
                    validation usual AUROC and the smoothed selection criterion (eval mode), head phase rates
                    (condition A), training-bag usual AUROC / NLL of stored states at the declared epochs, seconds
  validation_logits_per_epoch.npz   validation logits of every epoch (so the selection can be audited)
  predictions.csv   logits of the selected state for the training (replay), validation and assessment bags
  checkpoint.pt     the selected state
Training runs in float32 for the whole epoch budget (no early stopping); the epoch is chosen afterwards by the
frozen rule in select_epoch.
  complete.json     record of the fit, including the replay check of the checkpoint on the assessment bags
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patchmil_v5 as P                  # noqa: E402

V5 = Path(__file__).resolve().parents[1]
MIN_PER_CLASS = 4


# ------------------------------------------------------------------------------------------------- datasets
def load_dataset(name, cfg, with_eeg=True):
    if name == 'jin':
        import data_jin as D
        ds = D.load(n_inst=cfg['input']['jin']['instances'], with_eeg=with_eeg)
        splits = D.folds(ds['unit'], k=len(cfg['splits']['jin']), seed=cfg['fold_seed'])
        assert [s['split'] for s in splits] == [s['split'] for s in cfg['splits']['jin']]
        for s, frozen in zip(splits, cfg['splits']['jin']):
            assert all(s[k] == frozen[k] for k in ('train', 'validation', 'assessment')), 'folds differ from the frozen matrix'
        return ds, splits, D.split_index
    if name == 'mmn':
        import data_mmn as D
        ds = D.load(with_eeg=with_eeg)
        splits = D.folds(ds['unit'], k=len(cfg['splits']['mmn']), seed=cfg['fold_seed'])
        for s, frozen in zip(splits, cfg['splits']['mmn']):
            assert all(s[k] == frozen[k] for k in ('split', 'train', 'validation', 'assessment')), 'folds differ from the frozen matrix'
        return ds, splits, D.split_index
    raise ValueError(name)


# ------------------------------------------------------------------------------------------------- scores
def unit_weights(unit):
    """Every independent unit (identity unit for Jin, the single person for A1) carries the same total weight; mean 1."""
    counts = pd.Series(unit).map(pd.Series(unit).value_counts()).to_numpy()
    w = 1.0 / counts
    return (w / w.mean()).astype(np.float32)


def macro_nll(logit, y, unit):
    if not np.all(np.isfinite(logit)):
        raise FloatingPointError('non-finite logits')
    nll = nn.functional.binary_cross_entropy_with_logits(torch.as_tensor(logit, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64), reduction='none').numpy()
    return float(pd.Series(nll).groupby(np.asarray(unit)).mean().mean())


def macro_usual(logit, y, cell):
    """AUROC inside each cell (identity unit x task for Jin; person x session for A1) with >= 4 bags of each class,
    mean over the cells of a unit, then over units (cells are named 'unit/...').  NaN when no cell is scorable."""
    cells = {}
    for c in np.unique(cell):
        m = cell == c
        yy = y[m]
        if (yy == 1).sum() >= MIN_PER_CLASS and (yy == 0).sum() >= MIN_PER_CLASS:
            cells[c] = roc_auc_score(yy, logit[m])
    if not cells:
        return float('nan')
    s = pd.Series(cells)
    return float(s.groupby(s.index.str.split('/').str[0]).mean().mean())


# ------------------------------------------------------------------------------------------------- batches
def batch(ds, rows, device, sl=None):
    """(bags, instances, electrodes, samples) on `device`, with instance and electrode masks and instance times."""
    n, e = ds['n_inst'], ds['channels']
    x = torch.from_numpy(np.ascontiguousarray(ds['X'][rows])).to(device).float()
    x = x.reshape(len(rows), e, n, -1).permute(0, 2, 1, 3)
    channel_ok = torch.from_numpy(~ds['bad'][rows]).to(device)
    instance_ok = torch.from_numpy(ds['instance_ok'][rows]).to(device)
    tt = torch.from_numpy(ds['time']).to(device)[None].expand(len(rows), -1)
    return x, instance_ok, channel_ok, tt


@torch.no_grad()
def predict(model, ds, rows, device, cfg):
    model.eval()
    out = []
    for i in range(0, len(rows), cfg['eval_batch']):
            out.append(model(*batch(ds, rows[i:i + cfg['eval_batch']], device)).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def family_of(condition):
    return 'eegnet' if condition == 'E_eegnet' else 'patchmil'


def make_optimizer(model, hp):
    if hp['optimizer'] == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    if hp['optimizer'] == 'adam':
        return torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    raise ValueError(f"unknown optimizer {hp['optimizer']!r}")


def fingerprint(cfg, dataset):
    """Hashes of what a fit depends on: the frozen run matrix, the model, training and data code, and the data
    module's own input fingerprint.  A finished fit is reused on resume only when this fingerprint is unchanged."""
    import hashlib
    src = Path(__file__).resolve().parent
    files = ['patchmil_v5.py', 'train_v5.py', 'data_jin.py' if dataset == 'jin' else f'data_{dataset}.py']
    h = {f: hashlib.sha256((src / f).read_bytes()).hexdigest() for f in files}
    h['run_matrix'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    mod = __import__('data_jin' if dataset == 'jin' else f'data_{dataset}')
    h['data'] = hashlib.sha256(json.dumps(mod.fingerprint(), sort_keys=True).encode()).hexdigest()
    return h


def select_epoch(history, sched):
    """The frozen selection rule.  'smoothed_validation_usual_auroc': the epoch (from sched['first_eligible_epoch']
    on) with the highest centred 3-epoch running mean of the validation usual AUROC (NaN epochs ignored inside the
    window; ties -> the earliest epoch; no finite value at all -> the last epoch).  'final_epoch': the last epoch.
    Returns (epoch, criterion values per epoch)."""
    rule = sched['selection_rule']
    n = len(history)
    if rule == 'final_epoch':
        return n, [float('nan')] * n
    assert rule == 'smoothed_validation_usual_auroc', rule
    v = np.array([h['validation_usual_auroc'] for h in history], float)
    crit = []
    for e in range(n):
        w = v[max(0, e - 1):min(n, e + 2)]
        crit.append(float(np.nanmean(w)) if np.isfinite(w).any() else float('nan'))
    crit = np.array(crit)
    first = sched['first_eligible_epoch'] - 1
    elig = np.arange(n) >= first
    if not np.isfinite(crit[elig]).any():
        return n, crit.tolist()
    c = np.where(elig & np.isfinite(crit), crit, -np.inf)
    return int(np.flatnonzero(c == c.max())[0]) + 1, crit.tolist()


# ------------------------------------------------------------------------------------------------- one fit
def fit(condition, split, seed, cfg, ds, split_index, device, out, max_epochs=None, train_rows=None, fp=None):
    """Train one condition on one split with one seed for the full epoch budget, keep every epoch's state on the
    CPU, then select the epoch with the frozen rule (select_epoch).  `train_rows` (diagnostics only) restricts
    training to a subset of the training bags; the scientific runs never pass it."""
    out.mkdir(parents=True, exist_ok=True)
    family = family_of(condition)
    hp = cfg['optim'][family]
    sched = cfg['schedule']
    cap = max_epochs or sched['max_epochs']
    idx = split_index(ds, split)
    if train_rows is not None:
        assert set(train_rows) <= set(idx['train'])
        idx = dict(idx, train=np.asarray(train_rows))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)                                   # same minibatch order for every condition
    model = P.build(condition, channels=ds['channels'], sfreq=ds['sfreq']).to(device)
    opt = make_optimizer(model, hp)
    w_train = unit_weights(ds['unit'][idx['train']])
    y_all = torch.from_numpy(ds['y'])
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    history, states, val_logits, t0 = [], [], [], time.time()
    mb, acc = hp['microbatch'], hp['accumulate']
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    yv, uv, cv = ds['y'][idx['validation']], ds['unit'][idx['validation']], ds['cell'][idx['validation']]
    for epoch in range(1, cap + 1):
        model.train()
        order = rng.permutation(len(idx['train']))
        total, seen, gnorms = 0.0, 0.0, []
        opt.zero_grad(set_to_none=True)
        n_steps = math.ceil(len(order) / mb)
        for step, i in enumerate(range(0, len(order), mb)):
            sel = order[i:i + mb]
            rows = idx['train'][sel]
            logit = model(*batch(ds, rows, device))
            w = torch.from_numpy(w_train[sel]).to(device)
            loss_each = nn.functional.binary_cross_entropy_with_logits(logit.float(), y_all[rows].to(device), reduction='none')
            loss = (loss_each * w).sum() / (mb * acc)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite training loss at epoch {epoch}, step {step}')
            loss.backward()
            total, seen = total + float((loss_each.detach() * w).sum()), seen + float(w.sum())
            if (step + 1) % acc == 0 or step + 1 == n_steps:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))           # measures, never clips
                if not torch.isfinite(gn):
                    raise FloatingPointError(f'non-finite gradient norm at epoch {epoch}, step {step}')
                gnorms.append(float(gn))
                opt.step()
                opt.zero_grad(set_to_none=True)
                if family == 'eegnet':
                    model.apply_max_norm()
        vl = predict(model, ds, idx['validation'], device, cfg)
        val_logits.append(vl.astype(np.float32))
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        row = dict(epoch=epoch, train_loss=total / max(seen, 1e-9), steps=len(gnorms), grad_norm_median=float(np.median(gnorms)),
                   validation_nll=macro_nll(vl, yv, uv), validation_usual_auroc=macro_usual(vl, yv, cv), validation_logit_sd=float(np.std(vl)),
                   seconds=round(time.time() - t0, 1))
        if condition == 'A_full':
            for b, r in enumerate(model.relations):
                row[f'head_rates_block{b}'] = ' '.join(f'{v:.3f}' for v in (0.25 + 1.75 * r.rate_logits.detach().sigmoid()).cpu().tolist())
        history.append(row)
    seconds = time.time() - t0
    best_epoch, crit = select_epoch(history, sched)
    for h, c in zip(history, crit):
        h['selection_criterion'] = c
    best_state = states[best_epoch - 1]
    changed = sum(int(not torch.equal(initial[k], v)) for k, v in best_state.items() if v.dtype.is_floating_point)
    # training fit of the stored states (eval mode, training bags): a learning diagnostic, never used for selection
    yt, ut, ct = ds['y'][idx['train']], ds['unit'][idx['train']], ds['cell'][idx['train']]
    fitcheck = {}
    for e in sorted({e for e in sched['train_fit_epochs'] if e <= len(states)} | {best_epoch}):
        model.load_state_dict(states[e - 1])
        lt = predict(model, ds, idx['train'], device, cfg)
        fitcheck[e] = dict(train_usual_auroc=macro_usual(lt, yt, ct), train_nll=macro_nll(lt, yt, ut), train_logit_sd=float(np.std(lt)))
    for h in history:
        if h['epoch'] in fitcheck:
            h.update(fitcheck[h['epoch']])
    model.load_state_dict(best_state)
    logits = {k: predict(model, ds, idx[k], device, cfg) for k in ('train', 'validation', 'assessment')}
    if not all(np.all(np.isfinite(v)) for v in logits.values()):
        raise FloatingPointError('non-finite logits from the selected state')
    torch.save(dict(state=best_state, condition=condition, split=split['split'], seed=seed, epoch=best_epoch), out / 'checkpoint.pt')
    pd.concat([pd.DataFrame(dict(split=k, item=ds['item'][idx[k]], unit=ds['unit'][idx[k]], label=ds['y'][idx[k]].astype(int), logit=logits[k],
                                 n_valid_instances=ds['instance_ok'][idx[k]].sum(axis=1)))
               for k in logits]).to_csv(out / 'predictions.csv', index=False)
    np.savez_compressed(out / 'validation_logits_per_epoch.npz', item=ds['item'][idx['validation']], label=yv.astype(np.int8), logits=np.stack(val_logits))
    pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
    fresh = P.build(condition, channels=ds['channels'], sfreq=ds['sfreq']).to(device)              # replay from the saved file
    fresh.load_state_dict(torch.load(out / 'checkpoint.pt', map_location=device)['state'])
    replay = float(np.abs(predict(fresh, ds, idx['assessment'], device, cfg) - logits['assessment']).max()) if len(idx['assessment']) else 0.0
    if not np.isfinite(replay) or replay > 1e-4:
        raise RuntimeError(f'checkpoint replay differs from the saved predictions by {replay}')
    sel = history[best_epoch - 1]
    done = dict(condition=condition, split=split['split'], seed=seed, status='complete', epochs_run=len(history), selected_epoch=best_epoch,
                selection_rule=sched['selection_rule'], selection_criterion_at_selected=sel['selection_criterion'],
                validation_usual_auroc_at_selected=sel['validation_usual_auroc'], validation_nll_at_selected=sel['validation_nll'],
                train_loss_at_selected=sel['train_loss'], train_loss_last=history[-1]['train_loss'],
                train_usual_auroc_at_selected=fitcheck[best_epoch]['train_usual_auroc'], train_nll_at_selected=fitcheck[best_epoch]['train_nll'],
                train_usual_auroc_last=fitcheck.get(len(history), {}).get('train_usual_auroc'),
                tensors_changed_from_initial=changed, seconds=round(seconds, 1), parameters=P.count_parameters(model),
                peak_gpu_memory_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == 'cuda' else None,
                n_train=int(len(idx['train'])), n_validation=int(len(idx['validation'])), n_assessment=int(len(idx['assessment'])),
                replay_max_abs_difference=replay, finished=time.strftime('%Y-%m-%d %H:%M:%S'), fingerprint=fp,
                diagnostic_only=train_rows is not None or max_epochs is not None)
    (out / 'complete.json').write_text(json.dumps(done, indent=1))
    return done


# ------------------------------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=('jin', 'mmn'))
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--splits', nargs='*')
    ap.add_argument('--seeds', nargs='*', type=int)
    ap.add_argument('--runs', default=str(V5 / 'runs'))
    args = ap.parse_args()
    cfg = json.loads((V5 / f'RUN_MATRIX_{args.dataset.upper()}.json').read_text())
    assert cfg['dataset'] == args.dataset
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = False
    ds, splits, split_index = load_dataset(args.dataset, cfg)
    fp = fingerprint(cfg, args.dataset)
    runs = Path(args.runs) / args.dataset
    runs.mkdir(parents=True, exist_ok=True)
    ledger = runs / 'ledger.jsonl'
    # seed-major order: every condition of every split for seed 0 first, so that an interruption leaves complete seeds
    todo = [(c, s, seed) for seed in cfg['seeds'] for s in splits for c in cfg['conditions']
            if (not args.only or c in args.only) and (args.splits is None or s['split'] in args.splits) and (args.seeds is None or seed in args.seeds)]
    for c, s, seed in todo:
        out = runs / c / f"{s['split']}_seed{seed}"
        if (out / 'complete.json').exists():
            old = json.loads((out / 'complete.json').read_text())
            if old.get('fingerprint') != fp or old.get('diagnostic_only'):
                raise RuntimeError(f'{out}: an existing fit was made with different code, data or matrix; refusing to mix')
            continue
        past = [json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
        failures = sum(1 for e in past if e['condition'] == c and e['split'] == s['split'] and e['seed'] == seed and e.get('status') == 'FAILED')
        if failures >= 2:
            continue                                                          # final: reported as failed, never retried again
        for attempt in range(failures + 1, 3):
            entry = dict(condition=c, split=s['split'], seed=seed, attempt=attempt, started=time.strftime('%Y-%m-%d %H:%M:%S'))
            try:
                entry.update(fit(c, s, seed, cfg, ds, split_index, device, out, fp=fp))
            except Exception as exc:                                          # recorded, never dropped
                entry.update(status='FAILED', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-2000:])
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            with open(ledger, 'a') as fh:
                fh.write(json.dumps(entry) + '\n')
            print(json.dumps({k: entry.get(k) for k in ('condition', 'split', 'seed', 'attempt', 'status', 'epochs_run', 'selected_epoch', 'selected_value',
                                                        'train_loss_at_selected', 'seconds', 'peak_gpu_memory_mb', 'replay_max_abs_difference', 'error')}), flush=True)
            if entry.get('status') == 'complete':
                break


if __name__ == '__main__':
    main()
