"""Coverage of the mirror-balanced Jin scores W, X and T (Protocol J8: "the mirror-balanced scores W, X and T with their
coverage").  Coverage depends on the labels and the block/position structure only, not on any prediction.
Adopted on 19 Nov 2026, after the Jin results were first seen, from the independent audit's script
audit/jin_audit_agents_20261119/balanced/b_coverage.py (unchanged logic; only the output folder differs), because
evaluate_v5.py does not compute this coverage (audit finding, medium).

Run:  python src/jin_balanced_coverage_v5.py  ->  results/jin_balanced_coverage.txt (+ CSVs of probes and unit shares)
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1] / 'results'
ROOT = Path('/home/shailendra-yadav/IIT_Roorkee_v5_run')
sys.path.insert(0, str(ROOT / 'revision_v5_architecture' / 'src'))
sys.path.insert(0, str(ROOT / 'revision_v3' / 'src'))
import data_jin as DJ          # noqa: E402
import scoring as S            # noqa: E402
CP = S.CP

lines = []


def say(s=''):
    print(s, flush=True)
    lines.append(s)


def coverage(ds, rule):
    group, slot = (ds['block'], ds['pos']) if rule == 'W' else (ds['samepos'], ds['slot_block'])
    y = ds['y']
    seen = used = 0
    den_unit, den_cell = defaultdict(float), {}
    n_slotpairs = 0
    members = set()
    usable_pairs_by_unit = defaultdict(int)
    for c in np.unique(ds['cell']):
        m = ds['cell'] == c
        wins, cnt = CP.pair_counts(np.zeros(m.sum()), y[m], group[m], slot[m])     # score irrelevant for counts
        n_, d_, u_ = CP.balance(wins, cnt)
        seen += sum(cnt.values())
        used += u_
        den_unit[c.split('/')[0]] += d_
        den_cell[c] = d_
        usable = {l for l in {abs(k) for k in cnt} if cnt.get(l, 0) and cnt.get(-l, 0)}
        n_slotpairs += len(usable)
        usable_pairs_by_unit[c.split('/')[0]] += u_
        # membership (own code): probes of pairs whose slot pair is usable in this cell
        idx = np.flatnonzero(m)
        for g in np.unique(group[m]):
            k = idx[group[idx] == g]
            i1, i0 = k[y[k] == 1], k[y[k] == 0]
            for a in i1:
                for b in i0:
                    sa, sb = slot[a], slot[b]
                    if sa == sb:
                        continue
                    if (min(sa, sb) * 1000 + max(sa, sb)) in usable:
                        members.update((int(a), int(b)))
    den = pd.Series(den_unit)
    share = den / den.sum()
    mem = np.array(sorted(members))
    return dict(rule=rule, probes=len(y), pairs_seen=int(seen), pairs_usable=int(used), usable_share=used / seen,
                usable_slot_pairs=n_slotpairs, weight_sum=float(den.sum()), units_contributing=int((den > 0).sum()),
                units_total=len(den), cells_contributing=int(sum(v > 0 for v in den_cell.values())), cells_total=len(den_cell),
                largest_unit_share=float(share.max()), largest_unit=str(share.idxmax()), eff_units=float(1 / (share ** 2).sum()),
                member_probes=len(mem), member_mw=int(y[mem].sum()), member_units=len(set(ds['unit'][mem]))), members, share


for label, kw in (('v5 probe set (data_jin.load(), the 2,416 probes scored in v5)', {}),
                  ('v3 probe set (data_jin.load(apply_v5_checks=False), 2,424 probes; reproduces EVALUATION_ASSUMPTIONS.md)', dict(apply_v5_checks=False))):
    ds = DJ.load(with_eeg=False, **kw)
    say(f'== {label} ==')
    say(f'probes {len(ds["y"])} ({int(ds["y"].sum())} label 1), units {len(set(ds["unit"]))}, cells {len(np.unique(ds["cell"]))}')
    res = {}
    for rule in ('W', 'X'):
        r, mem, share = coverage(ds, rule)
        res[rule] = (r, mem, share)
        say(f'rule {rule}: pairs seen {r["pairs_seen"]}, usable (both orientations) {r["pairs_usable"]} ({100 * r["usable_share"]:.1f}%), '
            f'usable slot pairs {r["usable_slot_pairs"]}, sum of pair weights {r["weight_sum"]:.3f}; units contributing {r["units_contributing"]} of {r["units_total"]}, '
            f'cells contributing {r["cells_contributing"]} of {r["cells_total"]}; largest unit share {100 * r["largest_unit_share"]:.1f}% ({r["largest_unit"]}), '
            f'effective number of units {r["eff_units"]:.1f}; probes entering {r["member_probes"]} ({r["member_mw"]} label 1) from {r["member_units"]} units')
        if kw == {}:
            pd.DataFrame(dict(share=share)).rename_axis('unit').to_csv(HERE / f'jin_balanced_unit_share_{rule}.csv')
    same = res['W'][1] == res['X'][1]
    say(f'probes entering W == probes entering X: {same}')
    wsum, xsum = res['W'][0]['weight_sum'], res['X'][0]['weight_sum']
    say(f'weight sums W {wsum:.3f}, X {xsum:.3f}; data-derived A_W = {wsum / (wsum + xsum):.5f} (fixed constant used: {S.A_W:.5f} = 445/800)')
    if kw == {}:
        noncontrib = sorted(set(ds['unit']) - set(u for u in np.unique(ds['unit']) if res['W'][2].get(u, 0) > 0))
        say(f'units with zero weight under W: {noncontrib}; under X: '
            f'{sorted(set(ds["unit"]) - set(u for u in np.unique(ds["unit"]) if res["X"][2].get(u, 0) > 0))}')
        mem = np.array(sorted(res['W'][1]))
        pd.DataFrame(dict(item=ds['item'][mem], unit=ds['unit'][mem], task=ds['task'][mem], label=ds['y'][mem].astype(int))).to_csv(
            HERE / 'jin_balanced_probes_entering_W_and_X.csv', index=False)
        v5_members_items = set(ds['item'][mem].tolist())
        ds5 = ds
    else:
        mem3 = np.array(sorted(res['W'][1]))
        v3_members_items = set(ds['item'][mem3].tolist())
    say()

say(f'members: v5 {len(v5_members_items)}, v3 {len(v3_members_items)}, in v3 but not v5 {len(v3_members_items - v5_members_items)}, '
    f'in v5 but not v3 {len(v5_members_items - v3_members_items)}')
# which v3 probes did the v5 checks remove?
man = pd.read_csv(ROOT / 'revision_v3' / 'manifests' / 'probe_manifest_v3.csv')
chk = pd.read_csv(ROOT / 'revision_v5_architecture' / 'manifests' / 'jin_instances_v5.csv')
removed = chk[~chk.included].merge(man[['row', 'identity_unit', 'task', 'label', 'block_number', 'position_in_block', 'in_binary_analysis']],
                                   left_on='manifest_row', right_on='row')
removed = removed[removed.in_binary_analysis]
say(f'probes of the binary analysis removed by the v5 checks: {len(removed)}; of them members of the v3 W/X set: '
    f'{int(removed.manifest_row.isin(v3_members_items).sum())}')
say(removed[['manifest_row', 'recording', 'identity_unit', 'task', 'label', 'block_number', 'position_in_block', 'exclusion_reason']].to_string(index=False))
(HERE / 'jin_balanced_coverage.txt').write_text('\n'.join(lines) + '\n')
