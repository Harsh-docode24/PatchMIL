"""Jin: two scoring rules that no clock can pass.

Why: time_matched.py compared probes at the same position in a block, but a model given only the clock
still scored 0.551 there, because block and session also carry time.  This script closes that gap.

PLAN -- fixed before any of these results were seen (the rules were developed on synthetic data only:
        see synthetic_check.py)
  Mirror-balanced AUROC.  Take two time slots u and v of the same person.  Pairs made of a
  mind-wandering probe and an on-task probe that sit in slots u and v come in two orientations:
  mind-wandering in u, or mind-wandering in v.  The share of pairs the score ranks correctly is
  computed for each orientation separately and the two shares are averaged.  Whatever a clock does to
  the score in slot u compared with slot v, it helps one orientation exactly as much as it hurts the
  other, so ANY score that is a function of time plus noise gets 0.5 -- the clock need not be steady.
  Slot pairs are combined with weights 2*n1*n2/(n1+n2) (n1, n2 = pairs in the two orientations); a
  slot pair seen in one orientation only is dropped.  Balancing is done inside each person and task
  (a clock may act differently in the two tasks), then all balanced pairs are combined with the same
  weights.

  Rule W  SAME BLOCK.  Slots = the positions 1..9 in a block; the two probes come from the same block,
          so block and session cancel exactly, and any effect of position cancels by mirroring.
          PRIMARY: rule W for BASE (EEG band power).
  Rule X  SAME POSITION.  Slots = the blocks (session x block of that task); the two probes sit at the
          same position in different blocks, so position cancels exactly, and any effect of block or
          session cancels by mirroring.
          Complementary: W leaves out information that lives between blocks, X information that lives
          inside a block.  A score is taken to say something beyond the clock if it clears chance
          under either rule (two tests; both are shown, with the multiplicity stated).
  Secondary  the plain mean over persons with >= 20 balanced pairs; BASE+BEHAV minus BEHAV.
  Models     BASE, BEHAV, TIME, NO-EEG, BASE+BEHAV exactly as in time_matched.py, plus
             GBM          a non-linear model on the BASE features (gradient boosting: 200 trees of at
                          most 8 leaves, learning rate 0.05, L2 1.0, balanced classes; fixed, not tuned);
             CLOCK-POS    share of mind-wandering reports at that task and position among the OTHER
                          people;   CLOCK-BLOCK   the same share by task, session and block.
                          Both must score exactly 0.5 under W and X: a check of the construction.
  Chance     label shuffles, every model refitted each time:
               within-block shuffle   labels shuffled inside each block         (p-values for rule W)
               same-position shuffle  labels shuffled among probes at the same position in a block,
                                      inside person x task                      (p-values for rule X)
             Each rule is also shown against the other shuffle.
  Checks     (1) simulation on the real probe layout: reports that depend only on the clock, scores that
                 are nothing but a noisy clock;  (2) sensitivity: noise scores with an injected effect.
  Reading    BASE at chance under both rules: the EEG result under usual scoring was the clock.
             BASE above chance: EEG says something about the report beyond elapsed time.

Run:  python clock_proof.py          (add --dry to run the whole pipeline on shuffled labels)
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
N_PERM = 400
SEED = 20261121
MODELS = ['BASE', 'GBM', 'BEHAV', 'BASE+BEHAV', 'TIME', 'CLOCK-POS', 'CLOCK-BLOCK', 'NO-EEG']
KINDS = ['usual', 'W', 'X', 'W_person_mean', 'X_person_mean']
DIFF = 'BASE+BEHAV minus BEHAV'
MIN_PAIRS = 20


def pair_counts(score, y, group, slot):
    """Wins and counts of (mind-wandering, on-task) pairs formed inside each group, keyed by the pair
    of slots they occupy (slots are integers 1..999); the sign says which slot holds the
    mind-wandering probe (+ = the later slot)."""
    wins, cnt = {}, {}
    for g in np.unique(group):
        m = group == g
        i1, i0 = np.flatnonzero(m & (y == 1)), np.flatnonzero(m & (y == 0))
        if len(i1) == 0 or len(i0) == 0:
            continue
        d = score[i1][:, None] - score[i0][None, :]
        w = (d > 0) + 0.5 * (d == 0)
        a, b = slot[i1][:, None], slot[i0][None, :]
        key = np.sign(a - b) * (np.minimum(a, b) * 1000 + np.maximum(a, b))
        for l in np.unique(key):
            if l == 0:
                continue
            s = key == l
            wins[int(l)] = wins.get(int(l), 0.0) + float(w[s].sum())
            cnt[int(l)] = cnt.get(int(l), 0) + int(s.sum())
    return wins, cnt


def balance(wins, cnt):
    """Average the two orientations of every slot pair; weight slot pairs by effective pair count."""
    num = den = 0.0
    used = 0
    for l in {abs(k) for k in cnt}:
        a, b = cnt.get(l, 0), cnt.get(-l, 0)
        if a and b:
            w = 2.0 * a * b / (a + b)
            num += w * 0.5 * (wins[l] / a + wins[-l] / b)
            den += w
            used += a + b
    return num, den, used


def mirror_auc(score, y, person, cell, group, slot, use):
    """Mirror-balanced AUROC, balanced inside each cell (person x task).  Returns (pair-weighted value,
    per-person values, pairs seen, pairs used, effective number of balanced pairs)."""
    num, den, used, seen = {}, {}, {}, 0
    for c in np.unique(cell[use]):
        m = use & (cell == c)
        p = person[m][0]
        wins, cnt = pair_counts(score[m], y[m], group[m], slot[m])
        n_, d_, u_ = balance(wins, cnt)
        num[p], den[p], used[p] = num.get(p, 0.0) + n_, den.get(p, 0.0) + d_, used.get(p, 0) + u_
        seen += sum(cnt.values())
    per = pd.Series({p: num[p] / den[p] for p in num if used[p] >= MIN_PAIRS}, dtype=float)
    tot = sum(den.values())
    return (sum(num.values()) / tot if tot else np.nan), per, seen, sum(used.values()), tot


def clock_share(y, person, use, keys):
    """Share of mind-wandering reports among the OTHER people's probes with the same key."""
    s = np.full(len(y), np.nan)
    for p in np.unique(person[use]):
        tr, te = use & (person != p), use & (person == p)
        table = pd.Series(y[tr]).groupby(keys[tr]).agg(['mean', 'size'])
        ok = table['size'] >= 20
        s[te] = pd.Series(keys[te]).map(table['mean'][ok]).fillna(y[tr].mean()).to_numpy()
    return s


def gbm_scores(X, y, person, use):
    s = np.full(len(y), np.nan)
    for p in np.unique(person[use]):
        tr, te = use & (person != p), use & (person == p)
        clf = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=8, learning_rate=0.05, l2_regularization=1.0,
                                             class_weight='balanced', early_stopping=False, random_state=0)
        s[te] = clf.fit(X[tr], y[tr]).decision_function(X[te])
    return s


def all_scores(D, y):
    import time_matched as T
    sc = T.all_scores(D['Z'], D['C'], y, D['person'], D['task'], D['use'])      # BASE, BEHAV, TIME, NO-EEG, BASE+BEHAV
    sc['GBM'] = gbm_scores(D['Z']['BASE'], y, D['person'], D['use'])
    sc['CLOCK-POS'] = clock_share(y, D['person'], D['use'], D['key_pos'])
    sc['CLOCK-BLOCK'] = clock_share(y, D['person'], D['use'], D['key_block'])
    return sc


def rules(score, y, D):
    return (mirror_auc(score, y, D['person'], D['cell'], D['block'], D['pos'], D['use']),            # rule W
            mirror_auc(score, y, D['person'], D['cell'], D['samepos'], D['slot_block'], D['use']))   # rule X


def stats(sc, y, D):
    import analyze as A
    out = {}
    for k in MODELS:
        w, x = rules(sc[k], y, D)
        out[(k, 'usual')] = float(A.person_auc(sc[k], y, D['person'], D['task'], D['use']).mean())
        out[(k, 'W')], out[(k, 'W_person_mean')] = float(w[0]), float(w[1].mean())
        out[(k, 'X')], out[(k, 'X_person_mean')] = float(x[0]), float(x[1].mean())
    for kind in KINDS:
        out[(DIFF, kind)] = out[('BASE+BEHAV', kind)] - out[('BEHAV', kind)]
    return out


def one_shuffle(seed, groups, D):
    import time_matched as T
    yp = T.shuffle_within(D['y'], groups, D['use'], np.random.default_rng(seed))
    return stats(all_scores(D, yp), yp, D)


def main():
    import analyze as A
    import raise_signal as R
    import time_matched as T
    dry = '--dry' in sys.argv
    n_perm = 24 if dry else N_PERM
    rng = np.random.default_rng(SEED)
    meta, f, eye = R.load()
    bt = R.behaviour_and_time(meta)
    assert (bt.recording.values == meta.recording.values).all() and (bt.probe.values == meta.probe.values).all()
    n = len(meta)
    y, person, task, group = meta.label.to_numpy(), meta.person.to_numpy(), meta.task.to_numpy(), meta.group.to_numpy()
    valid = meta.ok.to_numpy(bool) & (meta['hist'].to_numpy() >= A.MIN_HIST_MAIN)
    use = valid & np.isfinite(y)
    raw = {'BASE': f['base'],
           'BEHAV': bt[['mean_rt', 'sd_rt', 'err_rate', 'last_rt', 'last_err']].to_numpy(float),
           'TIME': np.column_stack([meta['t0'].to_numpy(), bt.since_block_start, bt.probe_in_block, bt.block_no]).astype(float)}
    pos = bt.probe_in_block.to_numpy().astype(int)
    rank = meta.assign(b=bt.block_no.to_numpy()).groupby(['recording', 'task']).b.rank(method='dense').to_numpy().astype(int)
    recno = meta.groupby('person').recording.transform(lambda s: pd.factorize(s)[0]).to_numpy().astype(int)
    session = meta.session.to_numpy().astype(int)
    assert pos.min() >= 1 and pos.max() < 1000 and rank.min() >= 1 and rank.max() <= 9
    ptask = np.char.add(np.char.add(person.astype(str), '/'), task.astype(str))
    D = dict(y=y, person=person, task=task, use=use, pos=pos, slot_block=(recno + 1) * 10 + rank, cell=ptask,
             Z={k: A.zscore(v, group, valid) for k, v in raw.items()}, C={k: 45.0 / v.shape[1] for k, v in raw.items()},
             block=(meta.recording.astype(str) + '/' + bt.block_no.astype(int).astype(str)).to_numpy(),
             samepos=np.char.add(np.char.add(ptask, '/'), pos.astype(str)),
             key_pos=np.char.add(np.char.add(task.astype(str), '/'), pos.astype(str)),
             key_block=np.char.add(np.char.add(np.char.add(task.astype(str), '/s'), session.astype(str)),
                                   np.char.add('/b', rank.astype(str))))

    lines = []
    say = lambda s='': (print(s, flush=True), lines.append(s))
    if dry:
        y = D['y'] = T.shuffle_within(y, ptask, use, np.random.default_rng(123))
        say('*** DRY RUN: the labels below were shuffled inside person x task before anything else ***')

    sc = all_scores(D, y)
    obs = stats(sc, y, D)
    w, x = rules(sc['BASE'], y, D)
    say(f'labelled probes {use.sum()}, persons {len(np.unique(person[use]))}, blocks {len(np.unique(D["block"][use]))}; '
        f'probes per block: positions {pos[use].min()}..{pos[use].max()}; blocks per recording x task: up to {rank.max()}')
    say(f'rule W (same block):    pairs {w[2]}, usable after mirroring {w[3]}, effective balanced pairs {w[4]:.0f}; '
        f'persons with >= {MIN_PAIRS} usable pairs: {len(w[1])}')
    say(f'rule X (same position): pairs {x[2]}, usable after mirroring {x[3]}, effective balanced pairs {x[4]:.0f}; '
        f'persons with >= {MIN_PAIRS} usable pairs: {len(x[1])}')

    full = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one_shuffle)(SEED + i, D['block'], D) for i in range(n_perm)))
    kept = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one_shuffle)(SEED + 100_000 + i, D['samepos'], D) for i in range(n_perm)))
    p_of = lambda null, v: float(((null >= v - 1e-12).sum() + 1) / (len(null) + 1))

    rows = []
    titles = {'usual': 'usual scoring (AUROC inside person x task)',
              'W': 'RULE W: same block, mirror-balanced        <- primary; p from the within-block shuffle',
              'X': 'RULE X: same position, mirror-balanced     p from the same-position shuffle',
              'W_person_mean': 'rule W, plain mean over persons', 'X_person_mean': 'rule X, plain mean over persons'}
    for kind in KINDS:
        say(f'\n== {titles[kind]} ==')
        say('model                    observed   within-block shuffle            same-position shuffle')
        for k in MODELS + [DIFF]:
            o, a, b = obs[(k, kind)], full[(k, kind)], kept[(k, kind)]
            say(f'{k:23s}  {o:+.3f}     {a.mean():+.3f} +/- {a.std():.3f}  p = {p_of(a, o):.3f}      '
                f'{b.mean():+.3f} +/- {b.std():.3f}  p = {p_of(b, o):.3f}')
            rows.append(dict(model=k, scoring=kind, observed=o, within_block_null_mean=a.mean(), within_block_null_sd=a.std(),
                             p_within_block=p_of(a, o), same_position_null_mean=b.mean(), same_position_null_sd=b.std(),
                             p_same_position=p_of(b, o)))

    # ---- check 1: reports that depend only on the clock, scores that are only a noisy clock ------------------
    say('\n== simulation on the real probe layout: reports depend only on the clock, the score is only a clock ==')
    idx = np.flatnonzero(use)
    base = {p: np.clip(y[use & (person == p)].mean(), 0.05, 0.95) for p in np.unique(person[use])}
    off = np.array([logit(base[p]) for p in person[idx]])
    q, mid = pos[idx].astype(float), (rank[idx] == 2).astype(float)
    noise = lambda sd: sd * rng.standard_normal(len(idx))
    steep = dict(zip(np.unique(person[use]), np.abs(rng.normal(1.0, 0.8, len(base)))))
    st = np.array([steep[p] for p in person[idx]])
    cases = {'reports rise steadily in the block': (lambda: 0.15 * (q - 5.0), lambda: q + noise(3.0)),
             'reports commonest at both ends of the block': (lambda: 0.12 * (q - 5.0) ** 2 - 0.8, lambda: (q - 5.0) ** 2 + noise(6.0)),
             'reports commonest in the middle block': (lambda: 0.9 * mid - 0.3, lambda: mid + noise(1.0)),
             'steady rise whose strength differs by person': (lambda: 0.2 * st * (q - 5.0), lambda: st * q + noise(3.0))}
    sim_rows = []
    for name, (eta, score) in cases.items():
        v = []
        for _ in range(24 if dry else 300):
            ys = np.full(n, np.nan)
            ys[idx] = (rng.random(len(idx)) < expit(off + eta())).astype(float)
            s = np.full(n, np.nan)
            s[idx] = score()
            ws, xs = rules(s, ys, D)
            v.append((float(A.person_auc(s, ys, person, task, use).mean()), ws[0], xs[0]))
        v = np.array(v)
        say(f'   {name:46s} usual {v[:, 0].mean():.3f}   rule W {v[:, 1].mean():.3f}   rule X {v[:, 2].mean():.3f}')
        sim_rows.append(dict(case=name, usual=v[:, 0].mean(), rule_W=v[:, 1].mean(), rule_X=v[:, 2].mean(),
                             sd_usual=v[:, 0].std(), sd_W=v[:, 1].std(), sd_X=v[:, 2].std()))

    # ---- check 2: sensitivity ---------------------------------------------------------------------------------
    say('\n== sensitivity (noise scores with an injected effect of known size) ==')
    yy = np.where(use, y, 0.0)

    def stat_for(auc_true, r):
        s = norm.ppf(auc_true) * np.sqrt(2) * yy + r.standard_normal(n)
        ws, xs = rules(s, y, D)
        return ws[0], xs[0]
    null0 = np.array([stat_for(0.5, rng) for _ in range(100 if dry else 1000)])
    thr = np.quantile(null0, 0.95, axis=0)
    power = []
    for a_true in (0.52, 0.54, 0.56, 0.58, 0.60, 0.62):
        hit = np.mean([np.array(stat_for(a_true, rng)) > thr for _ in range(50 if dry else 300)], axis=0)
        power.append(dict(true_auroc=a_true, detected_W=hit[0], detected_X=hit[1]))
        say(f'   true AUROC {a_true:.2f}: detected by rule W {100 * hit[0]:.0f}% of the time, by rule X {100 * hit[1]:.0f}%')
    say(f'   (for a score that owes nothing to the other people\'s labels; chance spread +/- {null0[:, 0].std():.3f} and '
        f'+/- {null0[:, 1].std():.3f})')

    # ---- descriptives used for the figures -------------------------------------------------------------------
    alpha = D['Z']['BASE'].reshape(n, 9, 5)[:, :, 2].mean(axis=1)
    beta = D['Z']['BASE'].reshape(n, 9, 5)[:, :, 3].mean(axis=1)
    df = pd.DataFrame(dict(task=task, pos=pos, session=session, rank=rank, y=y, alpha=alpha, beta=beta))[use]
    agg = dict(n=('y', 'size'), mw_rate=('y', 'mean'), alpha_z=('alpha', 'mean'), beta_z=('beta', 'mean'))
    by_pos = df.groupby(['task', 'pos']).agg(**agg).reset_index()
    by_block = df.groupby(['task', 'session', 'rank']).agg(**agg).reset_index()
    say('\n== share of mind-wandering reports (and mean global alpha, z) by position in the block ==')
    for t, g in by_pos.groupby('task'):
        say(f'   {t:5s} ' + '  '.join(f'{int(r.pos)}: {r.mw_rate:.2f} ({r.alpha_z:+.2f})' for r in g.itertuples()))
    say('== the same by session and block ==')
    for t, g in by_block.groupby('task'):
        say(f'   {t:5s} ' + '  '.join(f's{int(r.session)}b{int(r.rank)}: {r.mw_rate:.2f} ({r.alpha_z:+.2f})' for r in g.itertuples()))

    if dry:
        say('\n*** DRY RUN finished; nothing saved ***')
        return
    pd.DataFrame(rows).to_csv(RES / 'clock_proof.csv', index=False)
    per = {}
    for k in MODELS:
        ws, xs = rules(sc[k], y, D)
        per[f'{k} | W'], per[f'{k} | X'] = ws[1], xs[1]
    pd.DataFrame(per).to_csv(RES / 'clock_proof_per_person.csv')
    full.to_csv(RES / 'clock_proof_null_within_block.csv', index=False)
    kept.to_csv(RES / 'clock_proof_null_same_position.csv', index=False)
    pd.DataFrame(power).to_csv(RES / 'clock_proof_power.csv', index=False)
    pd.DataFrame(sim_rows).to_csv(RES / 'clock_proof_simulation.csv', index=False)
    by_pos.to_csv(RES / 'descriptive_by_position.csv', index=False)
    by_block.to_csv(RES / 'descriptive_by_block.csv', index=False)
    (RES / 'clock_proof_summary.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
