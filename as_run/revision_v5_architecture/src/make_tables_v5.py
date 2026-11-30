"""Paper numbers and tables from the v5 result files (no score is computed here; values are only read and rounded).

Reads  results/<dataset>_{summary,contrasts,training,report}.*  for every dataset whose results exist (mmn, jin).
Writes paper_ieee/numbers_v5.tex      \\res{<dataset>/<key>/<field>} macros for every number quoted in the text
       paper_ieee/tab_scores_v5.tex   Table: assessment scores of the five conditions and the controls
       paper_ieee/tab_contrasts_v5.tex Table: the predeclared paired contrasts (primary A - B first)
       paper_ieee/tab_training_v5.tex Table: training diagnostics (selected epochs, training and validation AUROC)
A dataset without results is shown as "pending"; nothing is filled in by hand.
Also reads (22 Nov 2026 revision; RECONSTRUCTION_PROTOCOL.md, Addendum 5):
       cache/mmn_bags_v5/manifest.json                    counts from recordings to bags (written when the bags were built)
       results/posthoc_20261122/mmn_prestim_control.json  post-hoc pre-stimulus control (src/posthoc_mmn_prestim_v5.py)
       results/posthoc_20261122/jin_controls_posthoc.json post-hoc Jin control checks (src/posthoc_jin_controls_v5.py)

Run:  python src/make_tables_v5.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

V5 = Path(__file__).resolve().parents[1]
RES = V5 / 'results'
OUT = V5 / 'paper_ieee'
DATASETS = ['mmn', 'jin']
TITLE = {'mmn': 'Auditory change vs.\\ repetition', 'jin': 'Jin: mind wandering'}
UNIT = {'mmn': 'people', 'jin': 'identity units'}
BAG = {'mmn': 'bags', 'jin': 'probes'}
# row labels: since the editorial revision of 29 Nov 2026 (protocol Addendum 8) the paper calls condition A "full
# PatchMIL" and the 2-s instances "segments"; the conditions, fits and numbers are unchanged
MODELS = [('A_full', 'A: full PatchMIL'), ('B_mean', 'B: aggregator replaced by mean pooling'),
          ('C_attention', 'C: aggregator replaced by gated attention pooling'),
          ('D_nophase', 'D: phase ablation (no time encoding between segments)'), ('E_eegnet', 'E: EEGNet (reference)')]
# control rows: (row label, {dataset: summary model name})
CONTROLS = [('Prior', {'mmn': 'control:prior', 'jin': 'control:prior'}),
            ('Timing only', {'mmn': 'control:timing', 'jin': 'control:clock'}),
            ('Coverage only', {'mmn': 'control:coverage', 'jin': 'control:coverage'}),
            ('Classical features', {'mmn': 'control:erp', 'jin': 'control:bag_power'}),
            ('Behaviour', {'jin': 'control:behaviour'})]
CONTRASTS = [('AB', 'A_full', 'B_mean', 'A$-$B (primary)'), ('AD', 'A_full', 'D_nophase', 'A$-$D'),
             ('AC', 'A_full', 'C_attention', 'A$-$C'), ('CB', 'C_attention', 'B_mean', 'C$-$B'),
             ('AE', 'A_full', 'E_eegnet', 'A$-$E')]
PENDING = '\\textit{pending}'


def f(x, d=3):
    """Unsigned value with a typographic minus."""
    if x is None or not np.isfinite(x):
        return '--'
    s = f'{abs(x):.{d}f}'
    return ('$-$' + s) if x < 0 and s.strip('0.') else s


def sgn(x, d=3):
    """Signed difference; the sign of the unrounded value is kept (+0.000 / -0.000)."""
    if x is None or not np.isfinite(x):
        return '--'
    return ('$-$' if x < 0 else '$+$') + f'{abs(x):.{d}f}'


def plain(x, d=3):
    """Signed value without math mode, for the abstract (\\textminus needs textcomp, which the template loads)."""
    return ('\\textminus ' if x < 0 else '+') + f'{abs(x):.{d}f}'


def ci(lo, hi, signed=False, d=3):
    g = sgn if signed else f
    return f'[{g(lo, d)}, {g(hi, d)}]'


def load(dataset):
    p = {k: RES / f'{dataset}_{k}.csv' for k in ('summary', 'contrasts', 'training')}
    if not all(v.exists() for v in p.values()):
        return None
    out = {k: pd.read_csv(v) for k, v in p.items()}
    out['summary'] = out['summary'].set_index('model')
    out['training'] = out['training'].set_index('condition')
    head = (RES / f'{dataset}_report.txt').read_text().splitlines()[0]
    m = re.search(r'(\d+) bags \((\d+) label 1\), (\d+) units; fits complete (\d+) of (\d+)', head)
    out['counts'] = dict(bags=int(m[1]), positive=int(m[2]), units=int(m[3]), fits=int(m[4]), fitsplanned=int(m[5]))
    return out


def macros(dataset, r):
    rows = []

    def put(key, field, value):
        rows.append(f'\\resdef{{{dataset}/{key}/{field}}}{{{value}}}')

    c = r['counts']
    for k, v in c.items():
        put('counts', k, f'{v:,d}'.replace(',', '{,}'))
    s = r['summary']
    for model in s.index:
        key = model.replace('control:', '')
        row = s.loc[model]
        put(key, 'usual', f(row.usual_seed_mean_of_units))
        put(key, 'ci', ci(row.usual_ci_lo, row.usual_ci_hi))
        put(key, 'above', f'{int(row.units_above_half)}/{int(row.units)}')
        put(key, 'sdseed', f(row.usual_sd_over_seeds))
        # a control whose logit carries no ranking inside any cell (usual AUROC exactly 0.5: prior, MMN coverage) has
        # no meaningful calibration slope or intercept (its logits are constant within each fold)
        flat = model.startswith('control:') and abs(row.usual_seed_mean_of_units - 0.5) < 1e-12
        for col in ('nll', 'brier', 'reliability_gap', 'calibration_slope', 'calibration_intercept', 'W', 'X', 'T'):
            if col in s.columns:
                put(key, col.replace('_', ''), 'n/a' if flat and col.startswith('calibration') else f(row[col]))
        for col in [c_ for c_ in s.columns if c_.startswith('usual_') and c_ not in ('usual_seed_mean_of_units', 'usual_ci_lo', 'usual_ci_hi', 'usual_sd_over_seeds')]:
            put(key, col.replace('_', ''), f(row[col]))
    con = r['contrasts']
    for tag, a, b, _ in CONTRASTS:
        row = con[(con.a == a) & (con.b == b)]
        if not len(row):
            continue
        row = row.iloc[0]
        put(tag, 'diff', sgn(row.usual_difference))
        put(tag, 'ci', ci(row.usual_ci_lo, row.usual_ci_hi, signed=True))
        put(tag, 'positive', f'{int(row.units_positive)}/{int(row.units)}')
        put(tag, 'difftext', plain(row.usual_difference)); put(tag, 'lotext', plain(row.usual_ci_lo)); put(tag, 'hitext', plain(row.usual_ci_hi))
        for m in ('nll', 'brier'):
            put(tag, f'{m}diff', sgn(row[f'{m}_difference']))
            put(tag, f'{m}ci', ci(row[f'{m}_ci_lo'], row[f'{m}_ci_hi'], signed=True))
    # the secondary contrasts as a range (used for the exploratory dataset; refused unless every interval includes zero)
    sec = con[[(a_, b_) in [(a, b) for tag, a, b, _ in CONTRASTS if tag != 'AB'] for a_, b_ in zip(con.a, con.b)]]
    if len(sec) == 4:
        put('secondary', 'diffmin', sgn(sec.usual_difference.min())); put('secondary', 'diffmax', sgn(sec.usual_difference.max()))
        put('secondary', 'allincludezero', 'yes' if ((sec.usual_ci_lo < 0) & (sec.usual_ci_hi > 0)).all() else 'NO')
    # learning curves (results/<dataset>_histories.csv, one row per fit and epoch; results/<dataset>_fits.csv)
    hp, fp = RES / f'{dataset}_histories.csv', RES / f'{dataset}_fits.csv'
    h = pd.read_csv(hp) if hp.exists() else None
    fits = pd.read_csv(fp) if fp.exists() else None
    if h is not None and fits is not None:
        for model, g in h.groupby('condition'):
            late = g[g.epoch >= 6].groupby(['split', 'seed']).validation_usual_auroc.mean()
            put(model, 'valmeanlate', f(late.mean()))                                   # mean over fits of the epoch 6-40 mean
            e5 = g[g.epoch == 5].validation_usual_auroc
            put(model, 'valepochfive', f(e5.mean()))
            last = g[g.epoch == g.epoch.max()].train_usual_auroc
            put(model, 'nfits', str(len(last)))
            put(model, 'nlowtrain', str(int((last < 0.6).sum())))                        # fits whose training AUROC at the last epoch is < 0.6
            put(model, 'nfittedlast', str(int((last >= 0.6).sum())))                    # fits at or above 0.6 at the last epoch
            sel1 = fits[fits.condition == model][['split', 'seed', 'selected_epoch']]
            g1 = g.merge(sel1, on=['split', 'seed']); g1 = g1[g1.epoch == g1.selected_epoch]
            put(model, 'nweaksel', str(int((g1.train_usual_auroc < 0.6).sum())))          # selected states with training AUROC < 0.6
            if 'head_rates_block0' in g.columns and model == 'A_full':
                sel = fits[fits.condition == model][['split', 'seed', 'selected_epoch']]
                gg = g.merge(sel, on=['split', 'seed'])
                gg = gg[gg.epoch == gg.selected_epoch]
                rates = np.concatenate([np.array(s.split(), float) for col in ('head_rates_block0', 'head_rates_block1') for s in gg[col]])
                put(model, 'rateminsel', f(rates.min()))
                put(model, 'ratemaxsel', f(rates.max()))
    # ranges over groups of conditions, computed here so that no sentence depends on hand-picked end points
    groups = {'BtoD': ['B_mean', 'C_attention', 'D_nophase'], 'BtoE': ['B_mean', 'C_attention', 'D_nophase', 'E_eegnet'],
              'AtoD': ['A_full', 'B_mean', 'C_attention', 'D_nophase'], 'AtoC': ['A_full', 'B_mean', 'C_attention'],
              'nets': ['A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet']}
    for g, members in groups.items():
        mem = [m for m in members if m in s.index]
        for col, name in (('usual_seed_mean_of_units', 'usual'), ('nll', 'nll'), ('T', 'T')):
            if col in s.columns and mem:
                put(g, name + 'min', f(s.loc[mem, col].min())); put(g, name + 'max', f(s.loc[mem, col].max()))
        tr = r['training']
        mem_t = [m for m in members if m in tr.index]
        if mem_t:
            put(g, 'trainlastmin', f(tr.loc[mem_t, 'train_usual_auroc_last'].min())); put(g, 'trainlastmax', f(tr.loc[mem_t, 'train_usual_auroc_last'].max()))
        if hp.exists():
            late = h[(h.epoch >= 6) & h.condition.isin(mem)].groupby(['condition', 'split', 'seed']).validation_usual_auroc.mean().groupby('condition').mean()
            if len(late):
                put(g, 'valmeanlatemin', f(late.min())); put(g, 'valmeanlatemax', f(late.max()))
            sel = fits[fits.condition.isin(mem)][['condition', 'split', 'seed', 'selected_epoch']]
            hs = h.merge(sel, on=['condition', 'split', 'seed'])
            hs = hs[hs.epoch == hs.selected_epoch]
            weak = hs[hs.train_usual_auroc < 0.6]
            put(g, 'nweaksel', str(len(weak))); put(g, 'nsel', str(len(hs)))
            if len(weak):
                put(g, 'weakepochmin', str(int(weak.epoch.min()))); put(g, 'weakepochmax', str(int(weak.epoch.max())))
    # coverage of the mirror-balanced scores (Jin; results/jin_balanced_coverage.txt from src/jin_balanced_coverage_v5.py)
    cov = RES / f'{dataset}_balanced_coverage.txt'
    if cov.exists():
        txt = cov.read_text().split('== v3 probe set')[0]
        import re as _re
        mW = _re.search(r'rule W: pairs seen (\d+), usable \(both orientations\) (\d+).*?largest unit share ([\d.]+)%.*?effective number of units ([\d.]+); probes entering (\d+) \((\d+) label 1\) from (\d+) units', txt)
        mX = _re.search(r'rule X: pairs seen (\d+), usable \(both orientations\) (\d+).*?largest unit share ([\d.]+)%.*?effective number of units ([\d.]+)', txt)
        if mW and mX:
            put('balanced', 'probes', f'{int(mW[5]):,d}'.replace(',', '{,}')); put('balanced', 'positive', mW[6]); put('balanced', 'units', mW[7])
            put('balanced', 'Wusable', mW[2]); put('balanced', 'Xusable', mX[2]); put('balanced', 'Wshare', mW[3]); put('balanced', 'Xshare', mX[3])
            put('balanced', 'Weff', mW[4]); put('balanced', 'Xeff', mX[4])
    t = r['training']
    for model in t.index:
        row = t.loc[model]
        put(model, 'epochmedian', f'{row.selected_epoch_median:g}')
        put(model, 'epochrange', f'{int(row.selected_epoch_min)}--{int(row.selected_epoch_max)}')
        for col in ('train_usual_auroc_at_selected', 'train_usual_auroc_last', 'validation_usual_auroc_at_selected', 'train_loss_at_selected', 'train_loss_last'):
            put(model, col.replace('_', ''), f(row[col]))
        put(model, 'minutesperfit', f'{row.minutes_per_fit:.1f}')
        put(model, 'gpuhours', f'{row.total_hours:.1f}')
    return rows


def posthoc():
    """Macros for the path from recordings to bags and for the post-hoc checks of Addendum 5 (22 Nov 2026)."""
    rows = []

    def put(key, field, value):
        rows.append(f'\\resdef{{{key}/{field}}}{{{value}}}')

    def num(v):
        return f'{int(v):,d}'.replace(',', '{,}')

    man = V5 / 'cache' / 'mmn_bags_v5' / 'manifest.json'
    if man.exists():
        rec = json.loads(man.read_text())['recordings']
        tot = lambda k: sum(r[k] for r in rec)
        exc = lambda k: sum(r['excluded'].get(k, 0) for r in rec)
        put('mmn/acct', 'recordings', str(len(rec)))
        put('mmn/acct', 'stimuli', num(tot('n_stimuli')))
        put('mmn/acct', 'candchange', num(tot('candidates_change')))
        put('mmn/acct', 'candrepeat', num(tot('candidates_repeat')))
        put('mmn/acct', 'cand', num(tot('candidates_change') + tot('candidates_repeat')))
        for name, k in (('exclcatch', 'catch stimulus in the sequence'), ('exclcode', 'response or lead-in code in the window'),
                        ('exclioi', 'irregular onset interval'), ('excloverlap', 'overlaps a change bag')):
            put('mmn/acct', name, num(exc(k)))
        put('mmn/acct', 'keptchange', num(tot('kept_change')))
        put('mmn/acct', 'keptrepeat', num(tot('kept_repeat')))
        kept = [r['kept_change'] + r['kept_repeat'] for r in rec]
        put('mmn/acct', 'cellmin', str(min(kept)))
        put('mmn/acct', 'cellmax', str(max(kept)))
        ref = V5 / 'reference' / 'mmn_semantic_sequences'
        seqfile = {'as': 'as_conditions.csv', 'ac': 'aci_conditions.csv', 'ascr': 'acs_conditions.csv'}
        if ref.exists():                                    # stimuli actually played: the main trials of the owner's sequence file of each recording
            main_rows = {t: int((pd.read_csv(ref / fn).phase == 'main').sum()) for t, fn in seqfile.items()}
            put('mmn/acct', 'stimulitrue', num(sum(main_rows[r['task']] for r in rec)))
        for t in ('as', 'ac', 'ascr'):
            g = [r for r in rec if r['task'] == t]
            put(f'mmn/acct{t}', 'recordings', str(len(g)))
            put(f'mmn/acct{t}', 'keptchange', num(sum(r['kept_change'] for r in g)))
            put(f'mmn/acct{t}', 'keptrepeat', num(sum(r['kept_repeat'] for r in g)))
    pp = RES / 'posthoc_20261122' / 'mmn_prestim_control.json'
    if pp.exists():
        d = json.loads(pp.read_text())['results']
        for name, key in (('POST-bag', 'POSTbag'), ('PRE-bag', 'PREbag'), ('PRE-separate', 'PREsep'), ('POST-separate', 'POSTsep')):
            r = d[name]
            put(f'mmn/{key}', 'usual', f(r['usual']))
            put(f'mmn/{key}', 'ci', ci(*r['interval']))
            put(f'mmn/{key}', 'above', f"{r['above_half']}/{r['people']}")
        for name, key in (('PRE-bag minus PRE-separate', 'PREdiff'), ('POST-bag minus POST-separate', 'POSTdiff')):
            r = d[name]
            put(f'mmn/{key}', 'diff', sgn(r['difference']))
            put(f'mmn/{key}', 'ci', ci(*r['interval'], signed=True))
    # ---- the sounds behind the bags (src/posthoc_mmn_stimulus_identity_v5.py)
    pi = RES / 'posthoc_20261122' / 'mmn_stimulus_identity.json'
    if pi.exists():
        d = json.loads(pi.read_text())
        put('mmn/ident', 'seqsame', str(d['recordings_with_sequence_identical_to_file']))
        bags = pd.read_csv(RES / 'posthoc_20261122' / 'mmn_stimulus_identity_bags.csv')
        put('mmn/ident', 'positions', str(len(bags.drop_duplicates(['task', 'sequence_row']))))
        put('mmn/ident', 'maxshared', str(max(max(c['context_sounds_in_both'], c['target_sounds_in_both']) for c in d['by_condition'].values())))
        put('mmn/ident', 'maxsharedctx', str(max(c['context_sounds_in_both'] for c in d['by_condition'].values())))
        put('mmn/ident', 'maxsharedtgt', str(max(c['target_sounds_in_both'] for c in d['by_condition'].values())))
        put('mmn/acct', 'artefacts', str(d['pulses_with_two_values']))
        for t, c in d['by_condition'].items():
            for name, k in (('ctxchange', 'context_sounds_change'), ('ctxrepeat', 'context_sounds_repeat'), ('ctxboth', 'context_sounds_in_both'),
                            ('tgtboth', 'target_sounds_in_both'), ('sounds', None)):
                put(f'mmn/ident{t}', name, str(c[k] if k else c['sequence']['sounds']))
    # ---- transfer of the baseline across conditions (src/posthoc_mmn_transfer_v5.py; Addendum 6)
    pt = RES / 'posthoc_20261122' / 'mmn_transfer.json'
    if pt.exists():
        d = json.loads(pt.read_text())['leave_one_condition_out']
        put('mmn/loco', 'usual', f(d['all']['score'])); put('mmn/loco', 'ci', ci(*d['all']['interval'])); put('mmn/loco', 'above', f"{d['all']['above_half']}/{d['all']['people']}")
        for t in ('as', 'ac', 'ascr'):
            put(f'mmn/loco{t}', 'usual', f(d[t]['score'])); put(f'mmn/loco{t}', 'ci', ci(*d[t]['interval'])); put(f'mmn/loco{t}', 'frozen', f(d[t]['frozen']))
        put('mmn/loco', 'condmin', f(min(d[t]['score'] for t in ('as', 'ac', 'ascr')))); put('mmn/loco', 'condmax', f(max(d[t]['score'] for t in ('as', 'ac', 'ascr'))))
        put('mmn/loco', 'frozenmin', f(min(d[t]['frozen'] for t in ('as', 'ac', 'ascr')))); put('mmn/loco', 'frozenmax', f(max(d[t]['frozen'] for t in ('as', 'ac', 'ascr'))))
        put('mmn/loco', 'gapmax', f(max(d[t]['frozen_minus_held_out'] for t in ('as', 'ac', 'ascr'))))
    # ---- Jin controls with training-only standardisation, and scores on the probes that enter W and X (src/posthoc_jin_controls_v5.py)
    pj = RES / 'posthoc_20261122' / 'jin_controls_posthoc.json'
    if pj.exists():
        d = json.loads(pj.read_text())
        for name, key in (('clock', 'clockTR'), ('behaviour', 'behaviourTR'), ('v2_band_power', 'vtwoTR')):
            r = d['item4'][name]['training_only']
            put(f'jin/{key}', 'usual', f(r['usual'])); put(f'jin/{key}', 'ci', ci(*r['interval'])); put(f'jin/{key}', 'above', f"{r['above_half']}/{r['units']}")
            for k in 'WXT':
                put(f'jin/{key}', k, f(r[k]))
        i5 = d['item5']
        for name, key in (('clock|frozen', 'clock'), ('clock|training_only', 'clockTR'), ('behaviour|frozen', 'behaviour'), ('behaviour|training_only', 'behaviourTR')):
            put(f'jin/{key}', 'sub', f(i5[name]['usual_926']))
        put('jin/usual', 'probes', num(d['item4']['clock']['training_only']['probes'])); put('jin/usual', 'cells', str(d['item4']['clock']['training_only']['cells']))
        put('jin/sub', 'units', str(i5['clock|frozen']['units_926'])); put('jin/sub', 'cells', str(i5['clock|frozen']['cells_926'])); put('jin/sub', 'probes', str(i5['clock|frozen']['probes_926']))
        nets = [i5[n]['usual_926'] for n in ('A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet')]
        put('jin/nets', 'submin', f(min(nets))); put('jin/nets', 'submax', f(max(nets)))
    # ---- Jin exclusions by class (the v3 probe manifest and the v5 instance table) and the flag segment (audit agent, three passes)
    pm, pv = V5.parent / 'revision_v3' / 'manifests' / 'probe_manifest_v3.csv', V5 / 'manifests' / 'jin_instances_v5.csv'
    if pm.exists() and pv.exists():
        m, v5 = pd.read_csv(pm), pd.read_csv(pv)
        rej = m[~m.accepted_eeg.astype(bool)]
        put('jin/acct', 'probes', num(len(m))); put('jin/acct', 'histdrop', str(len(rej))); put('jin/acct', 'histdropmw', str(int((rej.label == 1).sum())))
        put('jin/acct', 'histdropot', str(int((rej.label == 0).sum()))); put('jin/acct', 'histdropnolabel', str(int((~rej.label.isin([0, 1])).sum())))
        acc = m[m.accepted_eeg.astype(bool)]
        put('jin/acct', 'nolabel', str(int((~acc.label.isin([0, 1])).sum())))
        b = m[m.in_binary_analysis.astype(bool)].merge(v5, left_on='row', right_on='manifest_row')
        full = b[b.exclusion_reason_y.fillna('').str.contains('every instance')]
        put('jin/acct', 'fullmask', str(len(full))); put('jin/acct', 'fullmaskmw', str(int((full.label == 1).sum()))); put('jin/acct', 'fullmaskot', str(int((full.label == 0).sum())))
        inc = b[b.included.astype(bool)]
        ok = inc[[f'inst{k}_ok' for k in range(5)]].to_numpy(bool)
        for tag, y in (('mw', 1), ('ot', 0)):
            k = (inc.label == y).to_numpy()
            put('jin/acct', f'maskinst{tag}', str(int((~ok[k]).sum()))); put('jin/acct', f'maskbags{tag}', str(int((~ok[k]).any(axis=1).sum())))
        short = inc[inc.history_seconds < 64]
        put('jin/acct', 'flaghist', str(len(short))); put('jin/acct', 'flaghistmw', str(int((short.label == 1).sum())))
    pk = V5 / 'audit' / 'review_20261122' / 'jin-flags-exclusions' / 'run3' / 'out' / 'KEY_NUMBERS.json'
    if pk.exists():
        k = json.loads(pk.read_text())
        q = k['analysed_categories']['questionnaire_eeg_in_segment']
        put('jin/acct', 'flagq', str(q['n'])); put('jin/acct', 'flagqmw', str(q['mind_wandering'])); put('jin/acct', 'flagqot', str(q['on_task']))
        put('jin/acct', 'flagqmedian', f"{k['reach']['questionnaire_seconds_in_segment']['median']:.0f}")
    return rows


def scores_table(R):
    n = {d: (f"{TITLE[d]} ({R[d]['counts']['units']} {UNIT[d]}, {R[d]['counts']['bags']:,d} {BAG[d]})" if R.get(d) else f'{TITLE[d]} (pending)') for d in DATASETS}
    L = ['% generated by src/make_tables_v5.py from results/<dataset>_summary.csv -- do not edit by hand',
         '\\begin{table*}[t]', '\\centering',
         '\\caption{Usual AUROC \\eqref{eq:usual} on unseen people (descriptive 95\\% interval), people above 0.5, NLL and Brier (all bags). Jin AUROC: 27 units.}',
         '\\label{tab:scores}', '\\scriptsize', '\\setlength{\\tabcolsep}{3.6pt}',
         '\\begin{tabular}{@{}l ccccc ccccc@{}}', '\\toprule',
         f' & \\multicolumn{{5}}{{c}}{{{n["mmn"]}}} & \\multicolumn{{5}}{{c}}{{{n["jin"]}}}\\\\',
         '\\cmidrule(lr){2-6}\\cmidrule(l){7-11}',
         'Model or control & AUROC & interval & $>$0.5 & NLL & Brier & AUROC & interval & $>$0.5 & NLL & Brier\\\\', '\\midrule']

    def cells(d, model):
        r = R.get(d)
        if r is None:
            return [PENDING, '', '', '', '']
        if model is None or model not in r['summary'].index:
            return ['--'] * 5
        row = r['summary'].loc[model]
        return [f(row.usual_seed_mean_of_units), ci(row.usual_ci_lo, row.usual_ci_hi), f'{int(row.units_above_half)}/{int(row.units)}', f(row.nll), f(row.brier)]

    for model, label in MODELS:
        L.append(' & '.join([label] + cells('mmn', model) + cells('jin', model)) + '\\\\')
    L.append('\\midrule')
    for label, names in CONTROLS:
        L.append(' & '.join([label] + cells('mmn', names.get('mmn')) + cells('jin', names.get('jin'))) + '\\\\')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    return L


def contrasts_table(R):
    L = ['% generated by src/make_tables_v5.py from results/<dataset>_contrasts.csv -- do not edit by hand',
         '\\begin{table}[t]', '\\centering',
         '\\caption{Predeclared paired contrasts of the usual AUROC (descriptive 95\\,\\% intervals; $>$0: people with a positive difference).}',
         '\\label{tab:contrasts}', '\\scriptsize', '\\setlength{\\tabcolsep}{2.2pt}',
         '\\begin{tabular}{@{}l cc cc@{}}', '\\toprule',
         ' & \\multicolumn{2}{c}{MMN} & \\multicolumn{2}{c}{Jin}\\\\', '\\cmidrule(lr){2-3}\\cmidrule(l){4-5}',
         'Contrast & $\\Delta$AUROC [interval] & $>$0 & $\\Delta$AUROC [interval] & $>$0\\\\', '\\midrule']

    def cells(d, a, b):
        r = R.get(d)
        if r is None:
            return [PENDING, '']
        con = r['contrasts']
        row = con[(con.a == a) & (con.b == b)]
        if not len(row):
            return ['--', '--']
        row = row.iloc[0]
        return [f"{sgn(row.usual_difference)} {ci(row.usual_ci_lo, row.usual_ci_hi, signed=True)}", f'{int(row.units_positive)}/{int(row.units)}']

    for tag, a, b, label in CONTRASTS:
        L.append(' & '.join([label] + cells('mmn', a, b) + cells('jin', a, b)) + '\\\\')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return L


def training_table(R):
    L = ['% generated by src/make_tables_v5.py from results/<dataset>_training.csv -- do not edit by hand',
         '\\begin{table}[t]', '\\centering',
         '\\caption{Training diagnostics (means over the 18 fits of a condition). Epoch: median and range of the selected epoch \\eqref{eq:select}. '
         'Train: usual AUROC on the training people at the selected epoch and at epoch 40. Val.: validation usual AUROC at the selected epoch.}',
         '\\label{tab:training}', '\\footnotesize', '\\setlength{\\tabcolsep}{2.4pt}',
         '\\begin{tabular}{@{}l cccc cccc@{}}', '\\toprule',
         ' & \\multicolumn{4}{c}{MMN} & \\multicolumn{4}{c}{Jin}\\\\', '\\cmidrule(lr){2-5}\\cmidrule(l){6-9}',
         ' & epoch & train & train$_{40}$ & val. & epoch & train & train$_{40}$ & val.\\\\', '\\midrule']

    def cells(d, model):
        r = R.get(d)
        if r is None:
            return [PENDING, '', '', '']
        if model not in r['training'].index:
            return ['--'] * 4
        row = r['training'].loc[model]
        return [f'{row.selected_epoch_median:g} ({int(row.selected_epoch_min)}--{int(row.selected_epoch_max)})', f(row.train_usual_auroc_at_selected),
                f(row.train_usual_auroc_last), f(row.validation_usual_auroc_at_selected)]

    for model, label in MODELS:
        L.append(' & '.join([label.split('\\,')[0]] + cells('mmn', model) + cells('jin', model)) + '\\\\')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return L


def main():
    R = {d: load(d) for d in DATASETS}
    head = ['% generated by src/make_tables_v5.py from results/*.csv -- do not edit by hand',
            '% \\res{<dataset>/<key>/<field>} prints a reported value; an unknown key prints a visible marker.',
            '\\makeatletter',
            '\\providecommand{\\resdef}[2]{\\expandafter\\def\\csname res@#1\\endcsname{#2}}',
            '\\providecommand{\\res}[1]{\\ifcsname res@#1\\endcsname\\csname res@#1\\endcsname\\else\\textbf{[??\\detokenize{#1}??]}\\fi}',
            '\\makeatother']
    body = []
    for d in DATASETS:
        body += [f'% ---- {d}: ' + ('results present' if R[d] is not None else 'results pending')]
        if R[d] is not None:
            body += macros(d, R[d])
    # cross-dataset count used in the abstract: fits of A whose training AUROC at the last epoch is at least 0.6
    nf, nt = 0, 0
    for d in DATASETS:
        hp = RES / f'{d}_histories.csv'
        if R[d] is not None and hp.exists():
            h = pd.read_csv(hp)
            a = h[(h.condition == 'A_full')]
            last = a[a.epoch == a.epoch.max()].train_usual_auroc
            nf += int((last >= 0.6).sum()); nt += len(last)
    if nt:
        body += [f'\\resdef{{both/A_full/nfitted}}{{{nf}}}', f'\\resdef{{both/A_full/nfits}}{{{nt}}}']
    # fits whose kept epoch is the last one (both datasets, all conditions)
    nl, na = 0, 0
    for d in DATASETS:
        fp = RES / f'{d}_fits.csv'
        if fp.exists():
            ff = pd.read_csv(fp)
            nl += int((ff.selected_epoch == ff.selected_epoch.max()).sum()) if ff.selected_epoch.max() == 40 else 0
            na += len(ff)
    if na:
        body += [f'\\resdef{{both/nets/nsellast}}{{{nl}}}', f'\\resdef{{both/nets/nfitsall}}{{{na}}}']
    # trainable parameters of every condition, as recorded by each fit in complete.json (the 18 fits of a condition
    # must agree); the aggregator's share is A minus B, which have the same encoder and classifier
    for d in DATASETS:
        counts = {}
        for model, _ in MODELS:
            ps = {json.loads(q.read_text())['parameters'] for q in (V5 / 'runs' / d / model).glob('*/complete.json')}
            if len(ps) == 1:
                counts[model] = ps.pop()
                body += [f'\\resdef{{{d}/{model}/params}}{{' + f'{counts[model]:,d}'.replace(',', '{,}') + '}']
        if 'A_full' in counts and 'B_mean' in counts:
            body += [f'\\resdef{{{d}/aggregator/params}}{{' + f"{counts['A_full'] - counts['B_mean']:,d}".replace(',', '{,}') + '}']
    # head-specific phase rates of condition A in the kept states: the training code logs them after every epoch
    # (history.csv, head_rates_block0/1: 8 heads x 2 blocks); smallest and largest value over the 18 fits of a dataset
    rates = {}
    for d in DATASETS:
        hp, fp = RES / f'{d}_histories.csv', RES / f'{d}_fits.csv'
        if hp.exists() and fp.exists():
            h, ff = pd.read_csv(hp), pd.read_csv(fp)
            kept = ff[ff.condition == 'A_full'][['split', 'seed', 'selected_epoch']].rename(columns={'selected_epoch': 'epoch'})
            rows = h[h.condition == 'A_full'].merge(kept, on=['split', 'seed', 'epoch'])
            vals = [float(v) for col in ('head_rates_block0', 'head_rates_block1') for cell in rows[col] for v in str(cell).split()]
            if len(vals) == 18 * 16:
                rates[d] = (min(vals), max(vals))
                body += [f'\\resdef{{{d}/A_full/ratemin}}{{{min(vals):.3f}}}', f'\\resdef{{{d}/A_full/ratemax}}{{{max(vals):.3f}}}']
    if len(rates) == len(DATASETS):
        body += [f'\\resdef{{both/A_full/ratemin}}{{{min(v[0] for v in rates.values()):.3f}}}',
                 f'\\resdef{{both/A_full/ratemax}}{{{max(v[1] for v in rates.values()):.3f}}}']
    body += ['% ---- recordings-to-bags counts and post-hoc checks (Addendum 5)'] + posthoc()
    (OUT / 'numbers_v5.tex').write_text('\n'.join(head + body) + '\n')
    (OUT / 'tab_scores_v5.tex').write_text('\n'.join(scores_table(R)) + '\n')
    (OUT / 'tab_contrasts_v5.tex').write_text('\n'.join(contrasts_table(R)) + '\n')
    (OUT / 'tab_training_v5.tex').write_text('\n'.join(training_table(R)) + '\n')
    print('datasets with results:', [d for d in DATASETS if R[d] is not None], '| macros:', sum(1 for b in body if b.startswith('\\resdef')))


if __name__ == '__main__':
    main()
