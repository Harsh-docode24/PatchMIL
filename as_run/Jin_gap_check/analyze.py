"""Gap-sweep decoding of thought reports from pre-probe EEG band power (Jin recordings).

ANALYSIS PLAN -- written before any decoding result was looked at
  Target    on-task (content answer 1 or 2) versus mind-wandering (3 or 5); answers 4 and 6 excluded.
  Unit      person.  Filename IDs 26 and 27 are kept together as one unit (one log file disagrees
            about which of the two it is), as in the draft.
  Metric    AUROC inside each person x task cell (needs >= 4 probes of each class), averaged over
            tasks within person, then over persons.  This ignores each person's base rate.
            95% interval: percentile bootstrap over persons.
  Window    10 s of EEG ending g seconds before the first probe question, g = 0.5, 1, 2, 5, 10, 21.
  Probes    one common subset for every gap: >= 31.5 s of uninterrupted task EEG before the probe.
  Features  log10 of the median band power over the window's frames; 5 bands x 9 scalp regions
            (median over good channels) = 45 features; z-scored inside recording x task using all
            valid probes (no labels involved).
  Model     L2 logistic regression, C = 1, balanced class weights, leave-one-person-out.
  PRIMARY   AUROC at g = 1 s minus AUROC at g = 21 s, paired over persons.
  Secondary (exploratory, all reported): 640 channel-level features (C = 0.01); features with block
            and linear time removed inside recording x task; within-person cross-validation;
            32-s windows at g = 1 versus 21; single-feature AUROCs; label-shuffle check.
  Controls  eyes-closed versus eyes-open posterior alpha; SART versus visual-search decoding.

Run:  python analyze.py        Needs: numpy pandas scikit-learn mne joblib
"""
import json
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'
RES = HERE / 'results'
GAPS = [0.5, 1, 2, 5, 10, 21]
L_MAIN, L_LONG = 10.0, 32.0
MIN_HIST_MAIN, MIN_HIST_LONG = 31.5, 53.5
MIN_PER_CLASS = 4
BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']
TASKS = ('sart', 'vs')
N_PERM = 200
SEED = 20261116
CONFIGS = [(g, L_MAIN) for g in GAPS] + [(1, L_LONG), (21, L_LONG)]


def frame_range(gap, length):
    """Frames (1 s long, 0.5 s hop, frame k ends 0.5 + 0.5k s before the probe) fully inside the window."""
    return int(round(2 * gap - 1)), int(round(2 * (gap + length) - 3))


def regions():
    mont = mne.channels.make_standard_montage('biosemi128')
    names = [f'{a}{i}' for a in 'ABCD' for i in range(1, 33)]
    assert mont.ch_names[:128] == names
    pos = np.array([mont.get_positions()['ch_pos'][c] for c in names])
    ap = np.digitize(pos[:, 1], np.quantile(pos[:, 1], [1 / 3, 2 / 3]))     # 0 posterior .. 2 anterior
    lr = np.digitize(pos[:, 0], np.quantile(pos[:, 0], [1 / 3, 2 / 3]))     # 0 left .. 2 right
    labels = [f'{a}-{l}' for a in ('post', 'cent', 'ant') for l in ('L', 'M', 'R')]
    return ap * 3 + lr, labels, ap


def load():
    metas, chan = [], {c: [] for c in CONFIGS}
    rest = []
    reg, reg_names, ap = regions()
    dirs = sorted((d for d in CACHE.glob('sub*_*') if (d / 'done.json').exists()),
                  key=lambda d: tuple(map(int, re.findall(r'\d+', d.name))))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for d in dirs:
            metas.append(pd.read_csv(d / 'probes.csv'))
            bp = np.load(d / 'probe_bp.npy')
            for c in CONFIGS:
                k0, k1 = frame_range(*c)
                chan[c].append(np.log10(np.nanmedian(bp[:, k0:k1 + 1], axis=1)))
            if (d / 'rest_EO.npy').exists() and (d / 'rest_EC.npy').exists():
                eo, ec = np.load(d / 'rest_EO.npy'), np.load(d / 'rest_EC.npy')
                a_eo = np.nanmedian(eo[:, ap == 0, 2], axis=1)
                a_ec = np.nanmedian(ec[:, ap == 0, 2], axis=1)
                rest.append(dict(recording=d.name, auroc=float((a_ec[:, None] > a_eo[None, :]).mean()),
                                 log_ratio=float(np.log10(np.median(a_ec) / np.median(a_eo)))))
        meta = pd.concat(metas, ignore_index=True)
        chan = {c: np.concatenate(v) for c, v in chan.items()}                 # (n, 128, 5)
        regf = {c: np.stack([np.nanmedian(v[:, reg == r], axis=1) for r in range(9)], axis=1)
                for c, v in chan.items()}                                      # (n, 9, 5)
    content = pd.to_numeric(meta.content, errors='coerce')
    meta['label'] = np.where(content.isin([1, 2]), 0.0, np.where(content.isin([3, 5]), 1.0, np.nan))
    meta['person'] = meta.subject.replace({27: 26})
    meta['group'] = meta.recording + '/' + meta.task
    return meta, chan, regf, reg_names, pd.DataFrame(rest)


def zscore(F, groups, valid):
    """z-score inside each group over valid rows; missing values become 0 (the group mean)."""
    Z = np.zeros_like(F, dtype=float)
    for g in np.unique(groups[valid]):
        m = valid & (groups == g)
        mu, sd = np.nanmean(F[m], axis=0), np.nanstd(F[m], axis=0)
        sd[~(sd > 0)] = 1.0
        Z[m] = (F[m] - mu) / sd
    Z[~np.isfinite(Z)] = 0.0
    return Z


def residualize(F, groups, valid, t0, block):
    """Remove block means and a linear time trend from every feature inside each group."""
    R = F.copy()
    for g in np.unique(groups[valid]):
        m = valid & (groups == g)
        tt = t0[m] - t0[m].mean()
        cols = [np.ones(m.sum()), tt / (tt.std() + 1e-9)]
        cols += [(block[m] == b).astype(float) for b in np.unique(block[m])[1:]]
        X = np.column_stack(cols)
        Y = np.where(np.isfinite(F[m]), F[m], np.nanmean(F[m], axis=0))
        Y = np.where(np.isfinite(Y), Y, 0.0)
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        R[m] = Y - X @ beta
    return R


def loso_scores(Z, y, person, use, C):
    scores = np.full(len(y), np.nan)
    for p in np.unique(person[use]):
        tr, te = use & (person != p), use & (person == p)
        clf = LogisticRegression(C=C, class_weight='balanced', max_iter=5000)
        clf.fit(Z[tr], y[tr])
        scores[te] = clf.decision_function(Z[te])
    return scores


def within_person_auc(Z, y, person, task, use, C=0.1, n_rep=5):
    reps = []
    for rep in range(n_rep):
        scores = np.full(len(y), np.nan)
        for p in np.unique(person[use]):
            idx = np.flatnonzero(use & (person == p))
            if min((y[idx] == 0).sum(), (y[idx] == 1).sum()) < 5:
                continue
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(idx, y[idx]):
                clf = LogisticRegression(C=C, class_weight='balanced', max_iter=5000)
                clf.fit(Z[idx[tr]], y[idx[tr]])
                scores[idx[te]] = clf.decision_function(Z[idx[te]])
        reps.append(person_auc(scores, y, person, task, use & np.isfinite(scores)))
    return pd.concat(reps, axis=1).mean(axis=1)


def person_auc(scores, y, person, task, use):
    out = {}
    for p in np.unique(person[use]):
        vals = []
        for t in TASKS:
            m = use & (person == p) & (task == t)
            if (y[m] == 1).sum() >= MIN_PER_CLASS and (y[m] == 0).sum() >= MIN_PER_CLASS:
                vals.append(roc_auc_score(y[m], scores[m]))
        if vals:
            out[p] = float(np.mean(vals))
    return pd.Series(out, dtype=float)


def boot_ci(v, rng, n=10000):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return np.quantile(m, [0.025, 0.975])


def signflip_p(d, rng, n=20000):
    d = np.asarray(d, float)
    null = (rng.choice([-1.0, 1.0], (n, len(d))) * d).mean(axis=1)
    return float((np.abs(null) >= abs(d.mean()) - 1e-15).mean())


def summarize(name, gap, auc, rng, chance=0.5):
    lo, hi = boot_ci(auc.values, rng)
    return dict(analysis=name, gap_s=gap, mean_auroc=auc.mean(), ci_lo=lo, ci_hi=hi, n_persons=len(auc),
                persons_above_chance=int((auc > chance).sum()), p_signflip=signflip_p(auc.values - chance, rng))


def paired(name, a, b, rng):
    common = a.index.intersection(b.index)
    d = (a[common] - b[common]).values
    lo, hi = boot_ci(d, rng)
    return dict(contrast=name, mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, n_persons=len(d),
                persons_positive=int((d > 0).sum()), p_signflip=signflip_p(d, rng))


def shuffled_run(seed, Zs, y, person, task, use):
    rng = np.random.default_rng(seed)
    yp = y.copy()
    for p in np.unique(person[use]):
        for t in TASKS:
            idx = np.flatnonzero(use & (person == p) & (task == t))
            yp[idx] = rng.permutation(yp[idx])
    return [person_auc(loso_scores(Z, yp, person, use, 1.0), yp, person, task, use).mean() for Z in Zs]


def main():
    RES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    meta, chan, regf, reg_names, rest = load()
    n = len(meta)
    y = meta.label.to_numpy()
    person, task, group = meta.person.to_numpy(), meta.task.to_numpy(), meta.group.to_numpy()
    t0, block, hist = meta['t0'].to_numpy(), meta['block'].to_numpy(), meta['hist'].to_numpy()
    ok = meta.ok.to_numpy(bool)
    valid = ok & (hist >= MIN_HIST_MAIN)
    valid_long = ok & (hist >= MIN_HIST_LONG)
    use, use_long = valid & np.isfinite(y), valid_long & np.isfinite(y)
    lines = []
    say = lambda s='': (print(s), lines.append(s))

    say(f'recordings {meta.recording.nunique()}, persons {meta.person.nunique()}, probes {n}, '
        f'features extracted {ok.sum()}')
    say(f'main subset (>= {MIN_HIST_MAIN} s history): {valid.sum()} probes, {use.sum()} labelled '
        f'({int((y[use] == 1).sum())} mind-wandering, {int((y[use] == 0).sum())} on-task)')
    say(f'long subset (>= {MIN_HIST_LONG} s history): {valid_long.sum()} probes, {use_long.sum()} labelled')

    # ---------------- positive controls ----------------------------------------------------------
    say('\n== positive controls ==')
    say(f'eyes closed vs open, posterior alpha, {len(rest)} session-1 recordings: mean frame AUROC '
        f'{rest.auroc.mean():.3f}, median {rest.auroc.median():.3f}, min {rest.auroc.min():.3f}; '
        f'closed > open in {(rest.log_ratio > 0).sum()}/{len(rest)}')
    Zt = zscore(regf[(1, L_MAIN)].reshape(n, -1), meta.recording.to_numpy(), valid)
    yt = (task == 'sart').astype(float)
    st = loso_scores(Zt, yt, person, valid, 1.0)
    task_auc = pd.Series({p: roc_auc_score(yt[valid & (person == p)], st[valid & (person == p)])
                          for p in np.unique(person[valid])})
    say(f'SART vs visual search from the same features, leave-one-person-out: mean AUROC '
        f'{task_auc.mean():.3f}, min {task_auc.min():.3f}')
    tot = person_auc(t0, y, person, task, use)
    r = summarize('time since recording start (no EEG)', np.nan, tot, rng)
    say(f"nuisance, time since recording start (no EEG): AUROC {r['mean_auroc']:.3f} "
        f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")

    # ---------------- gap sweep ------------------------------------------------------------------
    rows, per_person, contrasts = [r], {}, []

    def run(name, feats, C, subset_valid, subset_use, cfgs, detrend=False, within=False):
        res = {}
        for c in cfgs:
            F = feats[c].reshape(n, -1)
            if detrend:
                F = residualize(F, group, subset_valid, t0, block)
            Z = zscore(F, group, subset_valid)
            if within:
                auc = within_person_auc(Z, y, person, task, subset_use)
            else:
                auc = person_auc(loso_scores(Z, y, person, subset_use, C), y, person, task, subset_use)
            res[c[0]] = auc
            rows.append(summarize(name, c[0], auc, rng))
            per_person[f'{name} | gap {c[0]}'] = auc
        return res

    main_cfgs = [(g, L_MAIN) for g in GAPS]
    long_cfgs = [(1, L_LONG), (21, L_LONG)]
    primary = run('PRIMARY region features, cross-person', regf, 1.0, valid, use, main_cfgs)
    contrasts.append(paired('PRIMARY: gap 1 s minus gap 21 s (region, cross-person)', primary[1], primary[21], rng))
    contrasts.append(paired('gap 0.5 s minus gap 21 s (region, cross-person)', primary[0.5], primary[21], rng))
    s = run('channel features, cross-person', chan, 0.01, valid, use, main_cfgs)
    contrasts.append(paired('gap 1 s minus gap 21 s (channel, cross-person)', s[1], s[21], rng))
    s = run('region features, block+time removed, cross-person', regf, 1.0, valid, use, main_cfgs, detrend=True)
    contrasts.append(paired('gap 1 s minus gap 21 s (region, detrended, cross-person)', s[1], s[21], rng))
    s = run('region features, within-person CV', regf, 0.1, valid, use, main_cfgs, within=True)
    contrasts.append(paired('gap 1 s minus gap 21 s (region, within-person CV)', s[1], s[21], rng))
    s = run('region features, block+time removed, within-person CV', regf, 0.1, valid, use, main_cfgs,
            detrend=True, within=True)
    contrasts.append(paired('gap 1 s minus gap 21 s (region, detrended, within-person CV)', s[1], s[21], rng))
    s = run('32-s window, region features, cross-person', regf, 1.0, valid_long, use_long, long_cfgs)
    contrasts.append(paired('32-s window: gap 1 s minus gap 21 s (region, cross-person)', s[1], s[21], rng))

    # ---------------- label-shuffle check on the primary pipeline -------------------------------
    Zs = [zscore(regf[(g, L_MAIN)].reshape(n, -1), group, valid) for g in (1, 21)]
    null = np.array(Parallel(n_jobs=-1)(delayed(shuffled_run)(SEED + i, Zs, y, person, task, use)
                                        for i in range(N_PERM)))
    obs = np.array([primary[1].mean(), primary[21].mean()])
    perm = dict(n_perm=N_PERM, null_mean_gap1=float(null[:, 0].mean()), null_mean_gap21=float(null[:, 1].mean()),
                null_sd_gap1=float(null[:, 0].std()),
                p_gap1=float(((null[:, 0] >= obs[0]).sum() + 1) / (N_PERM + 1)),
                p_gap21=float(((null[:, 1] >= obs[1]).sum() + 1) / (N_PERM + 1)),
                p_diff=float(((np.abs(null[:, 0] - null[:, 1]) >= abs(obs[0] - obs[1])).sum() + 1) / (N_PERM + 1)))

    # ---------------- single features ------------------------------------------------------------
    uni = []
    for c in main_cfgs:
        Z = zscore(regf[c].reshape(n, -1), group, valid)
        for j in range(Z.shape[1]):
            auc = person_auc(Z[:, j], y, person, task, use)
            lo, hi = boot_ci(auc.values, rng, 4000)
            uni.append(dict(gap_s=c[0], region=reg_names[j // 5], band=BANDS[j % 5], mean_auroc=auc.mean(),
                            ci_lo=lo, ci_hi=hi, persons_above=int((auc > 0.5).sum()), n_persons=len(auc)))
    uni = pd.DataFrame(uni)

    # ---------------- report ---------------------------------------------------------------------
    sweep = pd.DataFrame(rows)
    con = pd.DataFrame(contrasts)
    say('\n== AUROC by gap (mean over persons [95% bootstrap interval], persons above 0.5) ==')
    for name, g in sweep.dropna(subset=['gap_s']).groupby('analysis', sort=False):
        say(name)
        for _, r in g.iterrows():
            say(f"   gap {r.gap_s:>4} s   {r.mean_auroc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]   "
                f"{r.persons_above_chance}/{r.n_persons}   sign-flip p = {r.p_signflip:.4f}")
    say('\n== contrasts (paired over persons) ==')
    for _, r in con.iterrows():
        say(f"{r.contrast}: {r.mean_diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]  positive in "
            f"{r.persons_positive}/{r.n_persons}  sign-flip p = {r.p_signflip:.4f}")
    say('\n== label-shuffle check, primary pipeline ==')
    say(json.dumps(perm))
    say('\n== single features: ten largest |AUROC - 0.5| at gap 1 s and the same features at gap 21 s ==')
    u1 = uni[uni.gap_s == 1].assign(dev=lambda d: (d.mean_auroc - 0.5).abs()).sort_values('dev', ascending=False)
    for _, r in u1.head(10).iterrows():
        far = uni[(uni.gap_s == 21) & (uni.region == r.region) & (uni.band == r.band)].iloc[0]
        say(f"   {r.region:7s} {r.band:6s} gap 1: {r.mean_auroc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]   "
            f"gap 21: {far.mean_auroc:.3f} [{far.ci_lo:.3f}, {far.ci_hi:.3f}]")

    sweep.to_csv(RES / 'auroc_by_gap.csv', index=False)
    con.to_csv(RES / 'contrasts.csv', index=False)
    uni.to_csv(RES / 'single_feature_auroc.csv', index=False)
    pd.DataFrame(per_person).to_csv(RES / 'per_person_auroc.csv')
    rest.to_csv(RES / 'eyes_closed_vs_open.csv', index=False)
    (RES / 'label_shuffle.json').write_text(json.dumps(perm, indent=1))
    (RES / 'summary.txt').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
