"""Live demonstration of PatchMIL on random input (no EEG data and no trained weights are needed).

Written for presenting the code next to the paper.  It is not part of the study and produced no reported number.
It shows three things:

1. The path of one 10-s auditory bag through the network, with the tensor shape after every stage.  The shapes
   are those of Fig. 1 of the paper.
2. The number of trainable parameters of every model of the study, checked against the numbers in the paper.
3. What "time-aware aggregation" means, in three small experiments on the untrained model:
   a. inside a relation block, adding one constant to all token times changes nothing (Eq. 6: time enters only
      as the difference between two tokens);
   b. shuffling the segments TOGETHER with their times does not change the output: the model knows the order of
      the segments only through their times;
   c. exchanging the times of two segments changes the output of full PatchMIL (A), but not of mean pooling (B)
      and not of the phase ablation (D), which have no time encoding.

Run:  python demo_patchmil.py              uses the commented edition of the model  (commented/)
      python demo_patchmil.py --as-run     uses the byte-identical as-run file      (as_run/)
Needs PyTorch; runs on the CPU in a few seconds.  The weights are random, so the logit itself means nothing.
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EDITION = 'as_run' if '--as-run' in sys.argv else 'commented'

# trainable parameters as recorded by the fits (complete.json) and printed in the paper for 64 electrodes
EXPECTED_PARAMETERS = {
    64: dict(A_full=123155, B_mean=47811, C_attention=56196, D_nophase=123139, E_eegnet=2257),     # auditory
    128: dict(A_full=127251, B_mean=51907, C_attention=60292, D_nophase=127235, E_eegnet=3281),    # Jin
}
NAMES = dict(A_full='A  full PatchMIL', B_mean='B  mean pooling', C_attention='C  gated attention pooling',
             D_nophase='D  phase ablation', E_eegnet='E  EEGNet (reference)')


def load_model_code(edition):
    """Import patchmil_v5.py from the chosen edition without touching sys.path."""
    path = HERE / edition / 'revision_v5_architecture' / 'src' / 'patchmil_v5.py'
    spec = importlib.util.spec_from_file_location(f'patchmil_v5_{edition}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def build(P, condition, electrodes=64, seed=0):
    """A model of the study with reproducible random weights, in evaluation mode (dropout off)."""
    torch.manual_seed(seed)
    return P.build(condition, channels=electrodes, sfreq=128).eval()


def one_auditory_bag(seed=1):
    """Random numbers in the layout of one auditory bag of the paper.

    Returns x (1, 5, 64, 256): 1 bag, N = 5 segments, E = 64 electrodes, L = 256 samples (2 s at 128 Hz);
    the two masks (all True); and the segment times in seconds relative to the target stimulus.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 5, 64, 256, generator=g)
    segment_ok = torch.ones(1, 5, dtype=torch.bool)          # m_i = 1: no segment is masked
    electrode_ok = torch.ones(1, 64, dtype=torch.bool)       # kappa_e = 1: no electrode is flagged
    time = torch.tensor([[-7.0, -5.0, -3.0, -1.0, 1.0]])     # midpoints of the five segments
    return x, segment_ok, electrode_ok, time


def part_1_shapes(P):
    print('1. One auditory bag through full PatchMIL (shapes as in Fig. 1)\n')
    model = build(P, 'A_full')
    x, segment_ok, electrode_ok, time = one_auditory_bag()
    seen = {}

    def keep(name):
        def hook(module, inputs, output):
            seen[name] = (tuple(inputs[0].shape), tuple(output.shape))
        return hook

    enc = model.encoder
    handles = [enc.patch.register_forward_hook(keep('patch')), enc.mix[-1].register_forward_hook(keep('mix')),
               enc.spatial.register_forward_hook(keep('spatial')), enc.register_forward_hook(keep('encoder')),
               model.relations[0].register_forward_hook(keep('relation')),
               model.classifier.register_forward_hook(keep('classifier'))]
    with torch.no_grad():
        logit = model(x, segment_ok, electrode_ok, time)
    for h in handles:
        h.remove()

    n, e, d, p = 5, 64, 64, 16
    rows = [
        ('input bag', tuple(x.shape), 'bags x N x E x L: 5 segments of 64 electrodes x 256 samples'),
        ('patch embedding', seen['patch'][1], f'(N*E) x D x P: every electrode becomes P = {p} patches of D = {d} features'),
        ('temporal patch mixing', seen['mix'][1], 'same shape: electrode and patch axes are kept'),
        ('electrode relation', seen['spatial'][1], f'(N*P) x E x D: at each of the {n * p} patches, {e} electrodes attend to one another'),
        ('segment pooling', seen['encoder'][1], 'N x D: one vector z_i per segment'),
        ('tokens [c; z_1..z_5]', seen['relation'][0], 'bags x (N+1) x D: classification token + 5 segment vectors'),
        ('after relation block 1', seen['relation'][1], 'same shape'),
        ('classifier', seen['classifier'][1], 'one logit per bag, read from the classification token'),
    ]
    for name, shape, meaning in rows:
        print(f'   {name:24s} {str(shape):18s} {meaning}')
    assert seen['patch'][1] == (n * e, d, p) and seen['spatial'][1] == (n * p, e, d)
    assert seen['encoder'][1] == (n, d) and seen['relation'][0] == (1, n + 1, d)
    print(f'\n   logit {logit.item():+.4f}  ->  probability of label 1: {torch.sigmoid(logit).item():.4f}'
          '   (random weights: the value means nothing)\n')


def part_2_parameters(P):
    print('2. Trainable parameters (must equal the numbers recorded by the fits and printed in the paper)\n')
    print(f'   {"model":30s} {"64 electrodes":>14s} {"128 electrodes":>15s}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                      # PyTorch notes that EEGNet's even kernels need padding
        for condition, name in NAMES.items():
            counts = [P.count_parameters(build(P, condition, electrodes)) for electrodes in (64, 128)]
            assert counts == [EXPECTED_PARAMETERS[64][condition], EXPECTED_PARAMETERS[128][condition]], condition
            print(f'   {name:30s} {counts[0]:14,d} {counts[1]:15,d}')
    aggregator = EXPECTED_PARAMETERS[64]['A_full'] - EXPECTED_PARAMETERS[64]['B_mean']
    print(f'\n   aggregator of full PatchMIL = A minus B = {aggregator:,d} parameters')
    print('   D has 16 fewer than A: the 8 head rates of each of the 2 blocks are not trained without a phase\n')


def part_3_time(P):
    print('3. What "time-aware aggregation" means (untrained models, the same random bag)\n')
    x, segment_ok, electrode_ok, time = one_auditory_bag()

    # (a) inside a relation block only time DIFFERENCES matter
    block = build(P, 'A_full').relations[0]
    tokens = torch.randn(1, 6, 64, generator=torch.Generator().manual_seed(2))
    valid = torch.ones(1, 6, dtype=torch.bool)
    token_time = torch.tensor([[0.0, -7.0, -5.0, -3.0, -1.0, 1.0]])   # the classification token sits at time 0
    with torch.no_grad():
        shift = (block(tokens, valid, token_time) - block(tokens, valid, token_time + 3.7)).abs().max().item()
    print(f'   a. all token times + 3.7 s            largest change of the block output: {shift:.1e}')
    assert shift < 1e-4

    with torch.no_grad():
        # (b) shuffle the segments together with their times
        order = torch.tensor([3, 0, 4, 1, 2])
        model = build(P, 'A_full')
        same = (model(x, segment_ok, electrode_ok, time)
                - model(x[:, order], segment_ok, electrode_ok, time[:, order])).abs().item()
        print(f'   b. segments shuffled with their times    change of the logit of A:           {same:.1e}')
        assert same < 1e-4

        # (c) exchange the times of the first and the last segment; the EEG stays where it is
        swapped = time.clone()
        swapped[0, 0], swapped[0, 4] = time[0, 4], time[0, 0]
        print('   c. times of segments 1 and 5 exchanged, EEG unchanged:')
        changes = {}
        for condition in ('A_full', 'B_mean', 'D_nophase'):
            model = build(P, condition)
            changes[condition] = (model(x, segment_ok, electrode_ok, time)
                                  - model(x, segment_ok, electrode_ok, swapped)).abs().item()
            print(f'        {NAMES[condition]:28s} change of the logit: {changes[condition]:.1e}')
        assert changes['A_full'] > 1e-6 and changes['B_mean'] == 0.0 and changes['D_nophase'] == 0.0
    print('\n   Full PatchMIL uses the segment times; mean pooling and the phase ablation ignore them.\n')


def main():
    P, path = load_model_code(EDITION)
    print(f'PatchMIL demonstration, PyTorch {torch.__version__}, model code: {path.relative_to(HERE)}\n')
    part_1_shapes(P)
    part_2_parameters(P)
    part_3_time(P)
    print('All checks passed.')


if __name__ == '__main__':
    main()
