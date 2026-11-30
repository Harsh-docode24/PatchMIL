"""Tests of the v5 reconstruction (src/patchmil_v5.py) against implementation C and against the PDF's statements.
Random inputs only; no EEG is read.

Run:  python tests/test_patchmil_v5.py      (CPU; about one minute)
"""
import math
import sys
from pathlib import Path

import torch

V5 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V5 / 'src'))
sys.path.insert(1, str(V5.parent / 'revision_v3' / 'src'))
import patchmil_v5 as P          # noqa: E402
import models as C               # noqa: E402  (implementation C, revision v3, unchanged)

torch.backends.cudnn.deterministic = True
MATRIX = ('A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet')
ALL = tuple(P.CONDITIONS)


def inputs(b=3, n=7, c=62, sf=200, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, c, 2 * sf, generator=g)
    inst = torch.ones(b, n, dtype=torch.bool)
    inst[1, 5:] = False                                         # a shorter bag (padding)
    chan = torch.ones(b, c, dtype=torch.bool)
    chan[2, 3] = False                                          # a flagged electrode
    tt = (1.0 + 2.0 * torch.arange(n, dtype=torch.float32))[None].expand(b, -1).clone()
    return x, inst, chan, tt


def test_full_model_is_identical_to_C():
    for c, sf, patch in ((62, 200, 25), (128, 128, 16), (14, 128, 16), (128, 256, 32), (64, 128, 16)):
        for cond, phase in (('A_full', 'full'), ('D_nophase', 'none'), ('x_sharedphase', 'shared')):
            torch.manual_seed(0)
            mc = C.PatchMIL(channels=c, patch_samples=patch, phase=phase)
            torch.manual_seed(0)
            mv = P.build(cond, channels=c, sfreq=sf)
            assert list(mc.state_dict()) == list(mv.state_dict())
            assert all(torch.equal(a, b) for a, b in zip(mc.state_dict().values(), mv.state_dict().values())), 'initial weights differ'
            with torch.no_grad():
                for r in (*mc.relations, *mv.relations):
                    r.rate_logits.normal_(generator=torch.Generator().manual_seed(5))       # heterogeneous head rates
            x, inst, chan, tt = inputs(c=c, sf=sf)
            mc.eval(), mv.eval()
            with torch.no_grad():
                assert torch.equal(mc(x, inst, chan, tt), mv(x, inst, chan, tt)), (cond, c, sf)
            torch.manual_seed(7)
            mc.train()
            oc = mc(x, inst, chan, tt)
            oc.sum().backward()
            torch.manual_seed(7)
            mv.train()
            ov = mv(x, inst, chan, tt)
            ov.sum().backward()
            assert torch.equal(oc, ov) and all(torch.equal(a.grad, b.grad) for a, b in zip(mc.parameters(), mv.parameters()) if a.grad is not None), (cond, c, sf)
    print('ok   test_full_model_is_identical_to_C (A, D and shared-phase equal C bit for bit in eval and train mode, gradients included; '
          '62/128/14/64 electrodes, 128/200/256 Hz, random head rates)')


def test_eegnet_is_identical_to_C_at_128_hz():
    torch.manual_seed(0)
    mc = C.EEGNetBag(channels=128, samples=256, pooling='mean').eval()
    torch.manual_seed(0)
    mv = P.build('E_eegnet', channels=128, sfreq=128).eval()
    assert list(mc.state_dict()) == list(mv.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(mc.state_dict().values(), mv.state_dict().values()))
    x, inst, chan, tt = inputs(c=128, sf=128)
    with torch.no_grad():
        assert torch.equal(mc(x, inst, chan, tt), mv(x, inst, chan, tt))
    for sf in (128, 200, 256):
        m = P.build('E_eegnet', channels=32, sfreq=sf)
        assert m.encoder.block1[0].kernel_size == (1, sf // 2)                # half a second, as in Lawhern et al.
    with torch.no_grad():
        mv.classifier.weight.mul_(10)
        mv.encoder.block1[2].weight.mul_(10)
    mv.apply_max_norm()
    assert abs(float(mv.classifier.weight.norm()) - 0.5) < 1e-6
    assert float(mv.encoder.block1[2].weight.flatten(1).norm(dim=1).max()) <= 1.0 + 1e-6
    print('ok   test_eegnet_is_identical_to_C_at_128_hz (initial weights and outputs; kernel half a second at 128/200/256 Hz; '
          'max-norm caps the logit weight at 0.5 and each depthwise filter at 1)')


def test_patches_are_125_ms():
    for sf, patch in ((128, 16), (200, 25), (256, 32), (512, 64), (1000, 125)):
        m = P.build('A_full', channels=19, sfreq=sf).eval()
        assert m.encoder.patch.kernel_size == (patch,) and m.encoder.patch.stride == (patch,)
        z, ev, w = m.encoder(torch.randn(2, 19, 2 * sf), torch.ones(2, 19, dtype=torch.bool), return_evidence=True)
        assert ev.shape == (2, 16, 19) and w.shape == (2, 16) and z.shape == (2, 64)
    for sf in (250, 500):                                       # 125 ms is not a whole number of samples: refuse
        try:
            P.build('A_full', channels=19, sfreq=sf)
        except AssertionError:
            continue
        raise AssertionError(f'{sf} Hz accepted')
    print('ok   test_patches_are_125_ms (16 patches of 125 ms per 2-s instance; 250/500 Hz refused instead of silently changing the duration)')


def test_padding_and_masks_do_not_change_outputs():
    for cond in ALL:
        torch.manual_seed(0)
        m = P.build(cond, channels=62, sfreq=200).eval()
        x, inst, chan, tt = inputs()
        with torch.no_grad():
            a = m(x, inst, chan, tt)
            x2 = x.clone()
            x2[1, 5:] = 1e3 * torch.randn_like(x2[1, 5:])           # garbage in padded instances
            x2[2, :, 3] = 1e3                                       # garbage in the flagged electrode
            b = m(x2, inst, chan, tt)
            single = m(x[1:2, :5], inst[1:2, :5], chan[1:2], tt[1:2, :5])   # the short bag alone, without padding
        assert torch.allclose(a, b, atol=1e-5), cond
        assert torch.allclose(a[1], single[0], atol=1e-5), cond
    print(f'ok   test_padding_and_masks_do_not_change_outputs (all {len(ALL)} variants)')


def test_order_sensitivity():
    x, inst, chan, tt = inputs()
    perm = torch.tensor([6, 2, 0, 4, 1, 3, 5])
    for cond in ALL:
        torch.manual_seed(0)
        m = P.build(cond, channels=62, sfreq=200).eval()
        with torch.no_grad():
            a = m(x[[0, 2]], inst[[0, 2]], chan[[0, 2]], tt[[0, 2]])
            b = m(x[[0, 2]][:, perm], inst[[0, 2]][:, perm], chan[[0, 2]], tt[[0, 2]])          # instances shuffled, times kept
        invariant = torch.allclose(a, b, atol=1e-5)
        expect = cond in ('B_mean', 'C_attention', 'D_nophase', 'E_eegnet', 'x_transformer')
        assert invariant == expect, (cond, invariant)
    print('ok   test_order_sensitivity (A depends on where each instance sits; B, C, D and E are permutation invariant)')


def test_phase_is_relative_time():
    """Rotary phase on queries and keys makes every relation score depend on time DIFFERENCES only: shifting the time
    of every token (classification token included) by the same amount leaves a relation block unchanged."""
    torch.manual_seed(0)
    block = P.DualPhaseRelation(64, 8, 0.0, 'full', True).eval()
    with torch.no_grad():
        block.rate_logits.normal_()                             # heterogeneous head rates
        h = torch.randn(2, 9, 64)
        valid = torch.ones(2, 9, dtype=torch.bool)
        tt = torch.cat((torch.zeros(2, 1), 1.0 + 2.0 * torch.arange(8.0)[None].expand(2, -1)), 1)
        assert torch.allclose(block(h, valid, tt), block(h, valid, tt + 37.0), atol=1e-4)
        assert not torch.allclose(block(h, valid, tt), block(h, valid, tt * 1.5), atol=1e-4)
    print('ok   test_phase_is_relative_time (relation scores depend on within-bag time differences only)')


def test_head_specific_rates_and_gate():
    full = P.build('A_full', channels=62, sfreq=200)
    shared = P.build('x_sharedphase', channels=62, sfreq=200)
    nogate = P.build('x_nogate', channels=62, sfreq=200)
    nophase = P.build('D_nophase', channels=62, sfreq=200)
    assert all(r.rate_logits.requires_grad for r in full.relations) and not any(r.rate_logits.requires_grad for r in shared.relations)
    assert not any(r.rate_logits.requires_grad for r in nophase.relations) and all(r.phase == 'none' for r in nophase.relations)
    m = full.relations[0].rate_multipliers()
    assert m.shape == (8, 4) and torch.all(m[:, :2] == 1) and torch.allclose(m[:, 2:], torch.full((8, 2), 1.125))
    # the rotation that forward() applies, against a direct computation with the expected rates
    rel = full.relations[0]
    with torch.no_grad():
        rel.rate_logits.copy_(torch.linspace(-3, 3, 8))
        q = torch.randn(2, 8, 6, 8)
        tt = torch.tensor([[0., -10, -8, -6, -4, -2]] * 2)
        rot = rel.rotate(q, tt)
        f = torch.logspace(math.log10(0.01), math.log10(0.5), 4)
        r = 0.25 + 1.75 * torch.sigmoid(torch.linspace(-3, 3, 8))
        mult = torch.ones(8, 4)
        mult[:, 2:] = r[:, None]
        ang = 2 * math.pi * tt[:, None, :, None] * f * mult[None, :, None]
        e, o = q[..., 0::2], q[..., 1::2]
        ref = torch.stack((e * ang.cos() - o * ang.sin(), e * ang.sin() + o * ang.cos()), -1).flatten(-2)
        assert torch.allclose(rot, ref, atol=1e-6)
    assert not any(hasattr(r, 'gate') for r in nogate.relations) and all(hasattr(r, 'gate') for r in full.relations)
    assert len(full.relations) == 2 and full.relations[0].heads == 8 and full.encoder.spatial.self_attn.num_heads == 4 and full.encoder.dim == 64
    assert len(full.encoder.mix) == 2
    print('ok   test_head_specific_rates_and_gate (8 bag heads, 4 electrode heads, dim 64, 2 mixing and 2 relation blocks; rates trainable only in A)')


def test_matched_encoders():
    """B, C and D share A's segment encoder exactly (same parameter names, shapes and initial values for the same seed)."""
    torch.manual_seed(0)
    a = P.build('A_full', channels=62, sfreq=200)
    ea = {k: v for k, v in a.state_dict().items() if k.startswith('encoder.')}
    for cond in ('B_mean', 'C_attention', 'D_nophase'):
        torch.manual_seed(0)
        m = P.build(cond, channels=62, sfreq=200)
        em = {k: v for k, v in m.state_dict().items() if k.startswith('encoder.')}
        assert list(ea) == list(em) and all(torch.equal(ea[k], em[k]) for k in ea), cond
    print('ok   test_matched_encoders (B, C, D start from the same encoder weights as A for the same seed)')


def test_bag_length_is_visible_without_eeg():
    """With constant content, the relation models can still distinguish bags of different lengths (count/position
    information), while mean and attention pooling cannot.  Bags of a fixed length are therefore used in v5."""
    torch.manual_seed(0)
    for cond, visible in (('A_full', True), ('D_nophase', True), ('B_mean', False), ('C_attention', False), ('E_eegnet', False)):
        m = P.build(cond, channels=62, sfreq=200).eval()
        x = torch.zeros(2, 20, 62, 400)
        inst = torch.ones(2, 20, dtype=torch.bool)
        inst[1, 13:] = False
        tt = (1.0 + 2.0 * torch.arange(20, dtype=torch.float32))[None].expand(2, -1)
        with torch.no_grad():
            out = m(x, inst, torch.ones(2, 62, dtype=torch.bool), tt, identical_instances=True)
        assert (abs(float(out[0] - out[1])) > 1e-6) == visible, (cond, out)
    print('ok   test_bag_length_is_visible_without_eeg (relation models see the number of instances even without EEG content)')


def test_gradients_reach_every_parameter():
    # the bias of a score that only enters a softmax over the same axis cancels (softmax is shift invariant); its
    # gradient is zero up to rounding by construction, in C as here
    inert = {'encoder.channel_score.bias', 'encoder.patch_score.bias', 'att_w.bias'}
    for cond in ALL:
        torch.manual_seed(0)
        m = P.build(cond, channels=62, sfreq=200).train()
        x, inst, chan, tt = inputs()
        m(x, inst, chan, tt).sum().backward()
        missing = [n for n, p in m.named_parameters() if p.requires_grad and n not in inert
                   and (p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0)]
        assert not missing, (cond, missing)
        for n in inert & {k for k, _ in m.named_parameters()}:
            assert float(dict(m.named_parameters())[n].grad.abs().max()) < 1e-5, (cond, n)
    print(f'ok   test_gradients_reach_every_parameter (all {len(ALL)} variants; the softmax-score biases are inert by construction)')


def parameter_table():
    rows = []
    for name, (c, sf) in {'Jin (128 electrodes, 128 Hz)': (128, 128)}.items():
        for cond in MATRIX:
            rows.append(f'   {name:32s} {cond:12s} {P.count_parameters(P.build(cond, channels=c, sfreq=sf)):9,d} trainable parameters')
    print('\n'.join(rows))


if __name__ == '__main__':
    test_full_model_is_identical_to_C()
    test_eegnet_is_identical_to_C_at_128_hz()
    test_patches_are_125_ms()
    test_padding_and_masks_do_not_change_outputs()
    test_order_sensitivity()
    test_phase_is_relative_time()
    test_head_specific_rates_and_gate()
    test_matched_encoders()
    test_bag_length_is_visible_without_eeg()
    test_gradients_reach_every_parameter()
    parameter_table()
