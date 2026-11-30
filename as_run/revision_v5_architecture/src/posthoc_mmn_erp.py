"""POST-HOC diagnostic (not part of the frozen protocol; written on 18 Nov 2026 after the MMN results were seen).

Where in the MMN bags does the change-minus-repeat difference lie?  Uses exactly the arrays the networks receive
(data_mmn.load: channel-wise z-score over the bag), the mean of Fz, FCz and Cz, and the target trigger at sample 1024
(the start of the last instance).  For each window: per-person mean of change bags minus mean of repeat bags, the
mean over the 22 people, the number of people with a positive difference, and a one-sample t over people.
Descriptive only: it fits nothing and changes nothing; it explains, it does not test, the near-chance PatchMIL scores.

Run:  python src/posthoc_mmn_erp.py  ->  audit/posthoc_mmn_erp.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import data_mmn as D            # noqa: E402
import mmn_bags as MB           # noqa: E402

WINDOWS_S = [(0.0, 0.3), (0.1, 0.25), (0.3, 0.45), (0.35, 0.4)]


def main():
    ds = D.load(with_eeg=True)
    X, y, unit = ds['X'], ds['y'].astype(int), np.asarray(ds['unit'])
    idx = [MB.BIOSEMI64.index(c) for c in ('Fz', 'FCz', 'Cz')]
    x = X[:, idx, :].astype(np.float64).mean(1)          # (bags, 1280 samples at 128 Hz)
    fs, t0 = 128, 1024
    lines = ['POST-HOC (after the results were seen): change minus repeat, mean of Fz/FCz/Cz, z-scored bags as the networks receive them',
             f'{len(y)} bags, {len(set(unit))} people; target trigger at sample {t0} (start of the last instance)']
    for a, b in WINDOWS_S:
        v = x[:, t0 + int(round(a * fs)): t0 + int(round(b * fs))].mean(1)
        per = pd.DataFrame(dict(u=unit, y=y, v=v)).groupby(['u', 'y']).v.mean().unstack()
        d = per[1] - per[0]
        t = d.mean() / d.std(ddof=1) * np.sqrt(len(d))
        lines.append(f'{int(a * 1000):3d}-{int(b * 1000)} ms after the target trigger: difference {d.mean():+.3f} z (SD over people {d.std(ddof=1):.3f}), '
                     f'positive in {int((d > 0).sum())}/{len(d)} people, t({len(d) - 1}) = {t:+.2f}')
    out = SRC.parent / 'audit' / 'posthoc_mmn_erp.txt'
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
