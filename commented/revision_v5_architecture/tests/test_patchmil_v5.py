"""Computational tests of PatchMIL and of its comparison models: synthetic inputs only, no EEG is read.

Commented edition (30 Nov 2026) of ``tests/test_patchmil_v5.py``.  The executable code is identical to the as-run
file (``as_run/revision_v5_architecture/tests/test_patchmil_v5.py``); only comments and docstrings differ
(``verify_same_code.py``).

What this file does
-------------------
It checks properties of ``src/patchmil_v5.py``, most of which the paper states in Sec. II (PatchMIL, Eqs. 1-9)
and in Sec. III (Evaluation Protocol, "Compared models").  Ten tests build the models with random weights, feed
them random numbers (test 9: zeros) and compare shapes, outputs, weights and gradients.  An eleventh function
prints the numbers of trainable parameters.

The tests check computational properties only, on the inputs they use.  They say nothing about how well a model
predicts; that is measured by the 180 fits of the study alone (Sec. IV, Table I).  The protocol lists the ten
tests as passed in its verification before launch (protocol, Part J, section J6).

The tests, in the order in which they run
-----------------------------------------
Each entry names the property that the test checks and the place in the paper that the property supports.

1.  ``test_full_model_is_identical_to_C`` -- equality with the v3-stage implementation
    (``revision_v3/src/models.py``).  Full PatchMIL (condition A), the phase ablation (D) and a shared-phase
    variant have the same initial weights, outputs and gradients as that implementation, bit for bit.
    Paper: the model of Sec. II; Sec. V, Limitations, notes that PatchMIL was first run at earlier stages of this
    project.
2.  ``test_eegnet_is_identical_to_C_at_128_hz`` -- the EEGNet reference (condition E) equals the v3-stage EEGNet
    at 128 Hz; its temporal kernel is half a second at 128, 200 and 256 Hz; its max-norm constraints act.
    Paper: Sec. III, "E, the reference, is EEGNet-8,2 ... with its max-norm constraints".
3.  ``test_patches_are_125_ms`` -- shapes.  A patch is 125 ms, a 2-s segment has P = 16 patches, the segment
    vector has D = 64 features, and the pooling weights have the shapes of Eqs. (3)-(4).
    Paper: Sec. II-A, patch embedding; Fig. 1.
4.  ``test_padding_and_masks_do_not_change_outputs`` -- masks of segments and electrodes.  The content of masked
    segments and of flagged electrodes does not change any logit.
    Paper: the masks m_i and kappa_e of Sec. II; the set F of Eq. (2); kappa_e in Eq. (3).
5.  ``test_order_sensitivity`` -- the role of time in the aggregator.  Only the models with a rotary phase depend
    on which time a segment has; B, C, D and E do not.
    Paper: Sec. I (mean and attention pooling ignore order and spacing); Sec. III (D has no time encoding
    between segments).
6.  ``test_phase_is_relative_time`` -- an invariance.  A relation block depends on differences of times only.
    Paper: Eq. (6) and the sentence that follows it.
7.  ``test_head_specific_rates_and_gate`` -- the phase of Eq. (5) with its shared and head-specific rates, the
    content gate of Eq. (8), and the sizes of the model (8 and 4 heads, D = 64, two blocks of each kind).
    Paper: Sec. II-A and Sec. II-B.
8.  ``test_matched_encoders`` -- B, C and D start from the encoder weights of A for the same seed.
    Paper: Sec. III, "Per seed, B-D start from A's encoder initialisation"; Sec. V, the matched contrast A-B.
9.  ``test_bag_length_is_visible_without_eeg`` -- with the same content in every segment, the logit of the
    relation aggregator (A, D) changes with the number of unmasked segments; that of B, C and E does not.
    Paper: Sec. III, Jin data (some Jin bags have masked segments) and the coverage-only control.
10. ``test_gradients_reach_every_parameter`` -- gradients.  Every trainable parameter receives a finite, non-zero
    gradient, except three biases that cannot change any output.
    Paper: the training of Sec. III and the parameter counts of Secs. II and III.

``parameter_table`` then prints the trainable parameters of the five conditions for 128 electrodes (Jin).

The tests use several numbers of electrodes and several sampling rates.  The two configurations of the study are
64 electrodes at 128 Hz (the auditory dataset, code name mmn) and 128 electrodes at 128 Hz (Jin), as fixed in the
run matrices (RUN_MATRIX_MMN.json, RUN_MATRIX_JIN.json: channels, sampling_rate_hz).

Words and symbols
-----------------
The code says "instance" for a 2-s segment (the instance of multiple-instance learning) and "channel" for an
electrode.  The comments use the words of the paper: segment (instance), electrode, bag, the encoder, the
aggregator.  Names and printed messages are code and keep the words of the code.  B, N, E, L, P, D, H and K are
used as in ``src/patchmil_v5.py``: bags in a batch, segments per bag, electrodes, samples per segment, patches per
segment, feature width, heads of the aggregator, coordinate pairs per head.

The module alias ``C`` below is the v3-stage implementation.  It is not condition C (gated attention pooling).
The names of two test functions and some printed messages use the letter in this first sense.

Inputs and outputs
------------------
The file reads no data file and writes no file.  It prints one line starting with "ok" for every test that
passes and then the parameter table.  A property that does not hold raises ``AssertionError`` and stops the run.

How to run
----------
From the folder ``revision_v5_architecture`` (the sibling folder ``revision_v3/src`` must be present)::

    python -B tests/test_patchmil_v5.py      (CPU only)

The as-run file gives "about one minute" for the run.  When this edition was checked, the run took about 10 s of
wall time (about 85 s of CPU time over several threads).
"""
import math
import sys
from pathlib import Path

import torch

# Make the two model files importable.  V5 is the folder revision_v5_architecture, one level above tests/.
#   V5/src/patchmil_v5.py              PatchMIL and its comparison models (the code under test)
#   V5/../revision_v3/src/models.py    the v3-stage implementation, the reference of tests 1 and 2
V5 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V5 / 'src'))
sys.path.insert(1, str(V5.parent / 'revision_v3' / 'src'))
import patchmil_v5 as P          # noqa: E402  (the code under test)
import models as C               # noqa: E402  (the v3-stage implementation; the alias is NOT condition C)

# This switch concerns cuDNN, that is, GPU runs only.  Nothing in this file is moved to a GPU.
torch.backends.cudnn.deterministic = True
# The five conditions of the study, as listed under "conditions" in RUN_MATRIX_MMN.json and RUN_MATRIX_JIN.json.
MATRIX = ('A_full', 'B_mean', 'C_attention', 'D_nophase', 'E_eegnet')
# All eight variants of patchmil_v5.CONDITIONS: the five above, then x_sharedphase, x_nogate and x_transformer.
# The three x_ variants are not in the run matrices; they exist for these tests.
ALL = tuple(P.CONDITIONS)


def inputs(b=3, n=7, c=62, sf=200, seed=1):
    """Random bags in the format of ``PatchMIL.forward``, with one short bag and one flagged electrode.

    Parameters
    ----------
    b : int
        Bags B in the batch.  The two masks below are set in bags 1 and 2, so at least three bags are needed.
    n : int
        Segments (instances) N per bag.  The default is 7, not the 5 of the study.
    c : int
        Electrodes (channels) E.
    sf : int
        Sampling rate in Hz.  A 2-s segment has ``2 * sf`` samples.
    seed : int
        Seed of a private random generator for ``x``.  The global generator of PyTorch is not used here.

    Returns
    -------
    x : Tensor, (b, n, c, 2 * sf)
        Standard-normal noise in place of the normalised EEG.
    inst : bool Tensor, (b, n)
        True for unmasked segments (m_i = 1 in the paper).  In bag 1 only the first five segments are unmasked.
    chan : bool Tensor, (b, c)
        True for unflagged electrodes (kappa_e = 1 in the paper).  Electrode 3 of bag 2 is flagged.
    tt : float32 Tensor, (b, n)
        Time of every segment in seconds: 1, 3, 5, ... (2 s apart), the same in every bag.

    Notes
    -----
    Bag 0 is complete, bag 1 exercises the segment mask and bag 2 the electrode mask.  The times are midpoints of
    consecutive 2-s segments counted from the start of the bag.  They are not the times of the study, which are
    counted from the labelled event (``instance_midpoints_s`` in the run matrices).
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, c, 2 * sf, generator=g)              # (B, N, E, L), L = 2 s * sf samples
    inst = torch.ones(b, n, dtype=torch.bool)                  # (B, N)
    inst[1, 5:] = False                                         # a shorter bag (padding)
    chan = torch.ones(b, c, dtype=torch.bool)                  # (B, E)
    chan[2, 3] = False                                          # a flagged electrode
    # (N,) -> (1, N) -> (B, N); clone() gives the tensor its own memory, expand() alone would only be a view
    tt = (1.0 + 2.0 * torch.arange(n, dtype=torch.float32))[None].expand(b, -1).clone()
    return x, inst, chan, tt


def test_full_model_is_identical_to_C():
    """Test 1: full PatchMIL is the same computation as the v3-stage implementation, bit for bit.

    Property.  For the same seed, ``patchmil_v5.build`` and the class ``PatchMIL`` of the v3 stage of this project
    (``revision_v3/src/models.py``, imported as ``C``) give

    * the same parameter names in the same order, and the same initial weights;
    * the same logits in evaluation mode;
    * the same logits and the same gradient of every parameter in training mode.

    Equality is exact (``torch.equal``), not approximate.  It is checked for three settings of the phase,

    * ``A_full`` (phase 'full'): full PatchMIL, condition A;
    * ``D_nophase`` (phase 'none'): the phase ablation, condition D;
    * ``x_sharedphase`` (phase 'shared'): every rate fixed at 1; not a study condition,

    and for five combinations of electrodes, sampling rate and samples per patch.  Two of them are the
    configurations of the study: 128 electrodes at 128 Hz (Jin) and 64 electrodes at 128 Hz (the auditory dataset,
    code name mmn).

    What it supports.  ``patchmil_v5.py`` adds a switch for the content gate, other aggregators and ``build``,
    which sets the samples per patch from the sampling rate.  The test shows, for the configurations it runs,
    that these additions left the full model unchanged: the model of Sec. II (Eqs. 1-9) is the same computation
    as the v3-stage network.  The paper notes that PatchMIL was first run at earlier stages of this project
    (Sec. V, Limitations).

    Notes
    -----
    The v3-stage class takes the samples per patch as an argument, whereas ``build`` derives them from 125 ms and
    the sampling rate.  The test gives both, so it also checks that derivation (25, 16 and 32 samples).

    At initialisation every head-specific rate is 1.125 (rho_h = 0).  The test therefore overwrites rho_h with
    random numbers before the outputs are compared, so that the heads turn at different rates.

    Conditions B and C and the variant without gate have no counterpart here: the v3-stage ``PatchMIL`` has the
    relation aggregator only, always with the gate.
    """
    # (electrodes E, sampling rate in Hz, samples per 125-ms patch).  128/128 is Jin and 64/128 the auditory
    # dataset (run matrices: channels, sampling_rate_hz, patch_samples).  The other three are not study data.
    for c, sf, patch in ((62, 200, 25), (128, 128, 16), (14, 128, 16), (128, 256, 32), (64, 128, 16)):
        # (name of the variant in patchmil_v5.CONDITIONS, value of ``phase`` in the v3-stage class)
        for cond, phase in (('A_full', 'full'), ('D_nophase', 'none'), ('x_sharedphase', 'shared')):
            # The same seed before each constructor.  The weights can only be equal if both constructors draw
            # their random numbers in the same order.
            torch.manual_seed(0)
            mc = C.PatchMIL(channels=c, patch_samples=patch, phase=phase)       # v3 stage: patch length given
            torch.manual_seed(0)
            mv = P.build(cond, channels=c, sfreq=sf)                            # this study: patch length derived
            # same parameter names in the same order, then the same values
            assert list(mc.state_dict()) == list(mv.state_dict())
            assert all(
                torch.equal(a, b) for a, b in zip(mc.state_dict().values(), mv.state_dict().values())
            ), 'initial weights differ'
            with torch.no_grad():
                # rho_h of every relation block of both models <- N(0, 1).  Each call makes a new generator with
                # seed 5, so every block of both models receives the same eight values.  With phase 'none' or
                # 'shared' the forward pass does not read rho_h, and the assignment has no effect.
                for r in (*mc.relations, *mv.relations):
                    r.rate_logits.normal_(generator=torch.Generator().manual_seed(5))   # heterogeneous head rates
            x, inst, chan, tt = inputs(c=c, sf=sf)             # x: (3, 7, E, 2*sf); bag 1 short, bag 2 one flag
            mc.eval(), mv.eval()                               # evaluation mode: dropout off
            with torch.no_grad():
                assert torch.equal(mc(x, inst, chan, tt), mv(x, inst, chan, tt)), (cond, c, sf)   # logits: (3,)
            # Training mode: dropout is random.  The global generator gets the same seed before each forward
            # pass, so that both models draw the same dropout masks.
            torch.manual_seed(7)
            mc.train()
            oc = mc(x, inst, chan, tt)
            oc.sum().backward()                                # gradients of the sum of the three logits
            torch.manual_seed(7)
            mv.train()
            ov = mv(x, inst, chan, tt)
            ov.sum().backward()
            # Logits and the gradient of every parameter are equal.  A parameter without gradient is skipped:
            # this is rho_h when the phase is 'none' or 'shared' (it is then not trainable).
            assert torch.equal(oc, ov) and all(
                torch.equal(a.grad, b.grad)
                for a, b in zip(mc.parameters(), mv.parameters()) if a.grad is not None), (cond, c, sf)
    print('ok   test_full_model_is_identical_to_C (A, D and shared-phase equal C bit for bit in eval and train mode, gradients included; '
          '62/128/14/64 electrodes, 128/200/256 Hz, random head rates)')


def test_eegnet_is_identical_to_C_at_128_hz():
    """Test 2: the EEGNet reference (condition E): equality with the v3 stage, kernel length and max-norm.

    Three properties.

    1. With 128 electrodes at 128 Hz and the same seed, ``build('E_eegnet', ...)`` and the v3-stage ``EEGNetBag``
       with mean pooling have the same state (weights and batch-normalisation buffers, same names and order) and
       the same logits in evaluation mode, exactly.
    2. At 128, 200 and 256 Hz the temporal convolution of block 1 has a kernel of ``sf // 2`` samples (64, 100
       and 128 samples), that is, half a second.
    3. ``apply_max_norm`` enforces both constraints: the weight of the logit has norm at most 0.5 and every
       depthwise spatial filter has norm at most 1.

    What it supports.  Sec. III, Compared models: "E, the reference, is EEGNet-8,2 ... with its max-norm
    constraints; it averages its segment features like B", and with it the row E of Table I.

    Notes
    -----
    Property 1 is checked at 128 Hz only, because the v3-stage encoder is built here with its default kernel of
    64 samples, which is half a second at 128 Hz.

    Property 1 covers the initial state and the forward pass, not the max-norm step.  The v3 stage capped the
    weight of the single logit at 0.25, this study caps it at 0.5 (protocol, section 2 and section J5; the
    docstring of ``patchmil_v5.EEGNetBag`` gives the reason).
    """
    torch.manual_seed(0)
    mc = C.EEGNetBag(channels=128, samples=256, pooling='mean').eval()        # v3 stage; 256 samples = 2 s
    torch.manual_seed(0)
    mv = P.build('E_eegnet', channels=128, sfreq=128).eval()                  # condition E of this study
    assert list(mc.state_dict()) == list(mv.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(mc.state_dict().values(), mv.state_dict().values()))
    x, inst, chan, tt = inputs(c=128, sf=128)                  # x: (3, 7, 128, 256)
    with torch.no_grad():
        assert torch.equal(mc(x, inst, chan, tt), mv(x, inst, chan, tt))      # logits: (3,); tt is not used by E
    for sf in (128, 200, 256):
        m = P.build('E_eegnet', channels=32, sfreq=sf)
        # block1[0] is the temporal convolution; its kernel is (1 electrode, sf/2 samples)
        assert m.encoder.block1[0].kernel_size == (1, sf // 2)                # half a second, as in Lawhern et al.
    with torch.no_grad():
        # Multiply both constrained weights by 10.  This puts them above their limits (their norms are about 0.6
        # at initialisation), so the two assertions below can only hold if the constraint acts.
        mv.classifier.weight.mul_(10)                          # weight of the logit: (1, 128)
        mv.encoder.block1[2].weight.mul_(10)                   # depthwise spatial filters: (16, 1, E, 1)
    mv.apply_max_norm()
    assert abs(float(mv.classifier.weight.norm()) - 0.5) < 1e-6               # capped exactly at 0.5
    # one norm per depthwise filter: (16, 1, E, 1) -> (16, E) -> (16,); the largest must not exceed 1
    assert float(mv.encoder.block1[2].weight.flatten(1).norm(dim=1).max()) <= 1.0 + 1e-6
    print('ok   test_eegnet_is_identical_to_C_at_128_hz (initial weights and outputs; kernel half a second at 128/200/256 Hz; '
          'max-norm caps the logit weight at 0.5 and each depthwise filter at 1)')


def test_patches_are_125_ms():
    """Test 3: a patch is 125 ms at each tested sampling rate, and the encoder returns the shapes of the paper.

    Property.  At 128, 200, 256, 512 and 1000 Hz the patch embedding has kernel = stride = 16, 25, 32, 64 and 125
    samples, which is 125 ms each time.  A 2-s segment then has P = 16 patches, and the encoder returns

    * the segment vector z with D = 64 features: (segments, 64);
    * the evidence weight alpha of every electrode at every patch (Eq. 3): (segments, 16, E);
    * the weight beta of every patch (Eq. 4): (segments, 16).

    At 250 and 500 Hz, 125 ms would be 31.25 and 62.5 samples.  ``build`` refuses these rates with an
    ``AssertionError``; it does not round, which would change the duration of a patch.

    What it supports.  Sec. II-A, patch embedding: kernel and stride of 0.125 s * f_s samples, the same for every
    electrode, and P = L / (samples per patch) = 16 patches of D = 64 features (also Fig. 1, "16 patches of
    125 ms").  The study itself uses 128 Hz only, that is 16 samples per patch (run matrices: patch_samples).
    """
    for sf, patch in ((128, 16), (200, 25), (256, 32), (512, 64), (1000, 125)):   # (Hz, samples in 125 ms)
        m = P.build('A_full', channels=19, sfreq=sf).eval()
        # non-overlapping patches: the stride equals the kernel
        assert m.encoder.patch.kernel_size == (patch,) and m.encoder.patch.stride == (patch,)
        # two segments of 19 electrodes and 2 s, all electrodes unflagged: x (2, 19, 2*sf), mask (2, 19)
        z, ev, w = m.encoder(torch.randn(2, 19, 2 * sf), torch.ones(2, 19, dtype=torch.bool), return_evidence=True)
        # alpha: (segments, P, E) = (2, 16, 19); beta: (segments, P) = (2, 16); z: (segments, D) = (2, 64)
        assert ev.shape == (2, 16, 19) and w.shape == (2, 16) and z.shape == (2, 64)
    for sf in (250, 500):                                       # 125 ms is not a whole number of samples: refuse
        try:
            P.build('A_full', channels=19, sfreq=sf)
        except AssertionError:
            continue                                            # refused, as required: go to the next rate
        raise AssertionError(f'{sf} Hz accepted')               # reached only if build() did not refuse
    print('ok   test_patches_are_125_ms (16 patches of 125 ms per 2-s instance; 250/500 Hz refused instead of silently changing the duration)')


def test_padding_and_masks_do_not_change_outputs():
    """Test 4: the content of masked segments and of flagged electrodes does not change any logit.

    Property, for all eight variants in evaluation mode (62 electrodes, 200 Hz):

    1. Replacing the content of the masked segments of bag 1 and of the flagged electrode of bag 2 by large
       numbers (of the order of 1000, against inputs of the order of 1) leaves every logit unchanged.
    2. The short bag gives the same logit when it is passed alone with its five unmasked segments as when it is
       padded to seven segments inside a batch of three bags.

    "Unchanged" and "the same" mean equal up to rounding (absolute tolerance 1e-5).

    What it supports.  Sec. II defines the masks m_i (unmasked segments) and kappa_e (unflagged electrodes).
    Flagged electrodes are excluded as attention keys (the set F in Eq. 2) and from the pooling over electrodes
    (kappa_e in Eq. 3).  Only the vectors of the unmasked segments reach the aggregator (Sec. II-B), and B
    averages the unmasked segment vectors (Sec. III).  The test shows that the code keeps masked data out of the
    result in all eight variants.

    Notes
    -----
    In the study 155 of the 2,416 Jin bags have masked segments; the auditory bags have none (protocol, J3 and
    Part M).  Both datasets have flagged electrodes.
    """
    for cond in ALL:
        torch.manual_seed(0)
        # evaluation mode: dropout is off, and the batch normalisation of EEGNet uses its stored statistics
        m = P.build(cond, channels=62, sfreq=200).eval()
        x, inst, chan, tt = inputs()                           # x: (3, 7, 62, 400)
        with torch.no_grad():
            a = m(x, inst, chan, tt)                           # reference logits: (3,)
            x2 = x.clone()
            x2[1, 5:] = 1e3 * torch.randn_like(x2[1, 5:])           # garbage in the masked (padded) segments
            x2[2, :, 3] = 1e3                                       # garbage in the flagged electrode
            b = m(x2, inst, chan, tt)                          # same masks, changed content behind the masks
            single = m(x[1:2, :5], inst[1:2, :5], chan[1:2], tt[1:2, :5])   # the short bag alone, without padding
        assert torch.allclose(a, b, atol=1e-5), cond           # property 1
        assert torch.allclose(a[1], single[0], atol=1e-5), cond   # property 2
    print(f'ok   test_padding_and_masks_do_not_change_outputs (all {len(ALL)} variants)')


def test_order_sensitivity():
    """Test 5: which models depend on the time at which a segment sits.

    The segments of a bag are put into another order while the vector of times stays as it is.  Every segment
    therefore keeps its content but receives the time of another position.

    Property, for all eight variants in evaluation mode at one random initialisation (seed 0):

    * the logits change for ``A_full``, ``x_sharedphase`` and ``x_nogate``, the three variants whose relation
      blocks rotate queries and keys by the time of the token (Eq. 5);
    * the logits stay the same (absolute tolerance 1e-5) for ``B_mean``, ``C_attention``, ``D_nophase``,
      ``E_eegnet`` and ``x_transformer``.

    What it supports.  Sec. I: mean and attention pooling ignore the order and spacing of the segments.  Sec. III:
    D keeps the relation blocks and the gate "but has no time encoding between segments".  D differs from A in
    the phase only and is invariant here, while A is not.  This is the difference that the contrast A-D of the
    paper addresses: it asks only whether the rotary phase matters inside the aggregator (Sec. V).

    Notes
    -----
    Bags 0 and 2 are used, in which all seven segments are unmasked; the short bag 1 is left out.
    """
    x, inst, chan, tt = inputs()                               # x: (3, 7, 62, 400)
    perm = torch.tensor([6, 2, 0, 4, 1, 3, 5])                 # a fixed reordering of the seven segments
    for cond in ALL:
        torch.manual_seed(0)
        m = P.build(cond, channels=62, sfreq=200).eval()
        with torch.no_grad():
            a = m(x[[0, 2]], inst[[0, 2]], chan[[0, 2]], tt[[0, 2]])            # original order: logits (2,)
            # segments shuffled, times kept: content and segment mask are reordered, electrode mask and tt not
            b = m(x[[0, 2]][:, perm], inst[[0, 2]][:, perm], chan[[0, 2]], tt[[0, 2]])
        invariant = torch.allclose(a, b, atol=1e-5)
        # the variants without any code of time or position; all others must NOT be invariant
        expect = cond in ('B_mean', 'C_attention', 'D_nophase', 'E_eegnet', 'x_transformer')
        assert invariant == expect, (cond, invariant)
    print('ok   test_order_sensitivity (A depends on where each instance sits; B, C, D and E are permutation invariant)')


def test_phase_is_relative_time():
    """Test 6: a relation block depends on DIFFERENCES of token times only.

    Queries and keys are rotated by the phase of their own token (Eq. 5).  The score of a query-key pair then
    depends on the difference of the two times alone, because R_h(tau_j)^T R_h(tau_l) = R_h(tau_l - tau_j).

    Property, for one ``DualPhaseRelation`` block with random weights and random head rates:

    * adding 37 s to the time of EVERY token, the first one included, leaves the output of the block unchanged
      (absolute tolerance 1e-4);
    * multiplying all times by 1.5 changes the differences and changes the output.

    What it supports.  Eq. (6) and the sentence after it: "time enters only as the difference tau_l - tau_j" (also
    stated in Fig. 1).

    Notes
    -----
    The block is tested on its own.  In ``PatchMIL.forward`` the classification token always has time 0, so a
    shift of the segment times alone changes their differences to that token.  That case is not tested here.
    """
    torch.manual_seed(0)
    # D = 64, H = 8 heads, dropout 0, phase 'full', with gate: a block as in condition A, but without dropout
    block = P.DualPhaseRelation(64, 8, 0.0, 'full', True).eval()
    with torch.no_grad():
        block.rate_logits.normal_()                             # heterogeneous head rates
        h = torch.randn(2, 9, 64)                              # tokens: (B, 1 + N, D) = (2, 9, 64)
        valid = torch.ones(2, 9, dtype=torch.bool)             # no token is masked
        # times in seconds, (2, 9): 0 for the first token (the place of the classification token), then
        # 1, 3, ..., 15 for eight segments 2 s apart
        tt = torch.cat((torch.zeros(2, 1), 1.0 + 2.0 * torch.arange(8.0)[None].expand(2, -1)), 1)
        assert torch.allclose(block(h, valid, tt), block(h, valid, tt + 37.0), atol=1e-4)       # common shift
        assert not torch.allclose(block(h, valid, tt), block(h, valid, tt * 1.5), atol=1e-4)    # other differences
    print('ok   test_phase_is_relative_time (relation scores depend on within-bag time differences only)')


def test_head_specific_rates_and_gate():
    """Test 7: the rates of the phase, the rotation itself, the content gate and the sizes of the model.

    Properties (62 electrodes, 200 Hz, untrained models):

    1. Trainability of rho_h.  The rate logits are trainable in ``A_full`` and not trainable in ``x_sharedphase``
       and ``D_nophase``; the relation blocks of D have phase 'none'.
    2. Initial rates (Eq. 5).  ``rate_multipliers`` returns r_{h,k} as (H, K) = (8, 4): 1 for the first two
       coordinate pairs of every head (the shared rate) and 0.25 + 1.75 * sigmoid(0) = 1.125 for the other two
       (the head-specific rate at the start).
    3. The rotation.  With rho_h set to eight different values, ``rotate`` gives the same result as Eq. (5)
       evaluated directly in this test: angle 2 pi f_k r_{h,k} tau, with f_k log-spaced from 0.01 to 0.5 cycles
       per second, applied as a plane rotation to the k-th pair of neighbouring coordinates of a head (coordinates
       0-1, 2-3, 4-5 and 6-7).
    4. The gate.  The relation blocks of ``A_full`` have the linear map of the content gate (Eq. 8); those of
       ``x_nogate`` do not.
    5. Sizes.  Two relation blocks with 8 heads, 4 heads in the electrode relation, D = 64, two blocks of temporal
       patch mixing.

    What it supports.  Sec. II-B: Eq. (5); the first K/2 coordinate pairs turn at the shared rate 1 in every
    head, the others at a rate 0.25 + 1.75 sigma(rho_h) that each head of each block learns, with rho_h = 0 and
    r = 1.125 at the start; two gated relation blocks; 8 heads of width 8, that is K = 4 coordinate pairs per
    head.  Sec. II-A: two residual blocks of temporal patch mixing, four heads in the electrode relation, D = 64.
    Sec. III: D is PatchMIL with the phase set to zero.

    Notes
    -----
    The printed message says "rates trainable only in A".  This refers to the three models compared in
    property 1.  ``x_nogate`` also has phase 'full', so its rates are trainable as well.
    """
    full = P.build('A_full', channels=62, sfreq=200)            # condition A
    shared = P.build('x_sharedphase', channels=62, sfreq=200)   # every rate fixed at 1; not in the study
    nogate = P.build('x_nogate', channels=62, sfreq=200)        # A without the content gate; not in the study
    nophase = P.build('D_nophase', channels=62, sfreq=200)      # condition D
    # property 1
    assert (all(r.rate_logits.requires_grad for r in full.relations)
            and not any(r.rate_logits.requires_grad for r in shared.relations))
    assert (not any(r.rate_logits.requires_grad for r in nophase.relations)
            and all(r.phase == 'none' for r in nophase.relations))
    # property 2: r_{h,k}, (H, K) = (8, 4); columns 0-1 shared rate, columns 2-3 head-specific rate
    m = full.relations[0].rate_multipliers()
    assert m.shape == (8, 4) and torch.all(m[:, :2] == 1) and torch.allclose(m[:, 2:], torch.full((8, 2), 1.125))
    # the rotation that forward() applies, against a direct computation with the expected rates
    rel = full.relations[0]
    with torch.no_grad():
        rel.rate_logits.copy_(torch.linspace(-3, 3, 8))        # rho_h: a different value for each of the 8 heads
        q = torch.randn(2, 8, 6, 8)                            # queries: (B, H, tokens, d_h) = (2, 8, 6, 8)
        # token times in seconds, (B, tokens): the classification token at 0, then the five segment times of a
        # Jin bag (run matrix: instance_midpoints_s)
        tt = torch.tensor([[0., -10, -8, -6, -4, -2]] * 2)
        rot = rel.rotate(q, tt)                                # the model's rotation: (2, 8, 6, 8)
        # Eq. (5) written out again.  f_k: (K,) = (4,), in cycles per second
        f = torch.logspace(math.log10(0.01), math.log10(0.5), 4)
        r = 0.25 + 1.75 * torch.sigmoid(torch.linspace(-3, 3, 8))   # r_h: (H,), from about 0.33 to about 1.92
        mult = torch.ones(8, 4)                                # r_{h,k}: (H, K); pairs 1-2 keep the shared rate 1
        mult[:, 2:] = r[:, None]                               # pairs 3-4 take the rate of their head
        # angle in radians: tau (B, 1, tokens, 1) * f (K,) * r (1, H, 1, K) -> (B, H, tokens, K)
        ang = 2 * math.pi * tt[:, None, :, None] * f * mult[None, :, None]
        e, o = q[..., 0::2], q[..., 1::2]                      # the two coordinates of a pair: (B, H, tokens, K)
        # rotate every pair by its angle and interleave the coordinates again: (B, H, tokens, K, 2) -> (..., d_h)
        ref = torch.stack((e * ang.cos() - o * ang.sin(), e * ang.sin() + o * ang.cos()), -1).flatten(-2)
        assert torch.allclose(rot, ref, atol=1e-6)             # property 3
    # property 4: the attribute ``gate`` is the linear map W_g, b_g of Eq. (8)
    assert (not any(hasattr(r, 'gate') for r in nogate.relations)
            and all(hasattr(r, 'gate') for r in full.relations))
    # property 5: sizes stated in Sec. II
    assert (len(full.relations) == 2 and full.relations[0].heads == 8
            and full.encoder.spatial.self_attn.num_heads == 4 and full.encoder.dim == 64)
    assert len(full.encoder.mix) == 2
    print('ok   test_head_specific_rates_and_gate (8 bag heads, 4 electrode heads, dim 64, 2 mixing and 2 relation blocks; rates trainable only in A)')


def test_matched_encoders():
    """Test 8: B, C and D start from exactly the encoder weights of A when the seed is the same.

    Property.  After ``torch.manual_seed(0)``, the models of conditions B, C and D have the same encoder
    parameters as the model of condition A: same names, same order, same initial values (``torch.equal``).

    What it supports.  Sec. III, Splits and metric: "Per seed, B-D start from A's encoder initialisation".
    Sec. V: A-B is a matched contrast in which the encoder design and its initial weights stay fixed and only the
    aggregator differs.

    Notes
    -----
    The property follows from the order of construction: ``PatchMIL.__init__`` builds the encoder before any
    parameter of the aggregator, so the random numbers of the encoder do not depend on the aggregator.

    Only the initial weights are shared.  Each condition then trains its own encoder (Sec. III: the encoder
    design, "which each trains anew").  This test shows what one seed gives; how the training code seeds a fit,
    and the batch order shared by the models, are not tested in this file.
    """
    torch.manual_seed(0)
    a = P.build('A_full', channels=62, sfreq=200)
    # the encoder's part of the state of A: all entries whose name starts with "encoder."
    ea = {k: v for k, v in a.state_dict().items() if k.startswith('encoder.')}
    for cond in ('B_mean', 'C_attention', 'D_nophase'):
        torch.manual_seed(0)                                   # the same seed as for A
        m = P.build(cond, channels=62, sfreq=200)
        em = {k: v for k, v in m.state_dict().items() if k.startswith('encoder.')}
        assert list(ea) == list(em) and all(torch.equal(ea[k], em[k]) for k in ea), cond
    print('ok   test_matched_encoders (B, C, D start from the same encoder weights as A for the same seed)')


def test_bag_length_is_visible_without_eeg():
    """Test 9: the relation aggregator can sense the number of unmasked segments without any EEG content.

    Two bags hold the same constant input (zeros) in every segment.  Bag 0 has 20 unmasked segments, bag 1 has
    13.  The vectors of all unmasked segments are then equal, so the two logits can differ only through the
    number of unmasked segments or their times.

    Property, in evaluation mode:

    * ``A_full`` and ``D_nophase`` give different logits for the two bags (difference above 1e-6);
    * ``B_mean``, ``C_attention`` and ``E_eegnet`` give the same logit.

    D has no phase, so in D the difference cannot come from the times: it comes from the number of unmasked
    segments, which changes the attention weights between the classification token and the segment tokens.

    What it supports.  Every bag of the study has the same grid of five segments (run matrices: instances = 5).
    The number of UNMASKED segments can still differ on Jin, where segments that overlap artefact marks are
    masked (Sec. III, Jin data): 327 segments in 155 of the 2,416 bags (protocol, J3).  In those bags the
    aggregator of A and D can respond to the number of unmasked segments as such, whereas the pooling of B, C and
    E gives the same logit for any number of identical segment vectors.  The coverage-only control of Sec. III
    and Table I scores what the number of unmasked segments and of flagged electrodes predicts on its own.  The
    auditory bags have no masked segments (protocol, Part M).

    Notes
    -----
    ``identical_instances=True`` makes ``PatchMIL`` encode one segment per bag and repeat its vector; EEGNet
    accepts the argument and ignores it.
    """
    torch.manual_seed(0)
    # (variant, whether the two logits are expected to differ)
    for cond, visible in (('A_full', True), ('D_nophase', True),
                          ('B_mean', False), ('C_attention', False), ('E_eegnet', False)):
        m = P.build(cond, channels=62, sfreq=200).eval()
        x = torch.zeros(2, 20, 62, 400)                        # (B, N, E, L): constant content, 20 segments of 2 s
        inst = torch.ones(2, 20, dtype=torch.bool)
        inst[1, 13:] = False                                   # bag 1: only the first 13 segments are unmasked
        tt = (1.0 + 2.0 * torch.arange(20, dtype=torch.float32))[None].expand(2, -1)   # (2, 20): 1, 3, ..., 39 s
        with torch.no_grad():
            # all 62 electrodes unflagged; logits: (2,)
            out = m(x, inst, torch.ones(2, 62, dtype=torch.bool), tt, identical_instances=True)
        assert (abs(float(out[0] - out[1])) > 1e-6) == visible, (cond, out)
    print('ok   test_bag_length_is_visible_without_eeg (relation models see the number of instances even without EEG content)')


def test_gradients_reach_every_parameter():
    """Test 10: every trainable parameter receives a finite, non-zero gradient; three biases are inert.

    Property, for all eight variants in training mode (62 electrodes, 200 Hz; the batch of ``inputs`` with its
    short bag and its flagged electrode).  After one backward pass of the sum of the logits:

    * every trainable parameter outside the set ``inert`` has a gradient that exists, is finite and is not zero
      everywhere.  For ``A_full`` this includes the rate logits rho_h, so the head-specific rates can be learned;
    * the parameters in ``inert`` have a gradient below 1e-5 in absolute value.

    The inert parameters are the biases of the three linear scores that enter a softmax only: the score over
    electrodes (Eq. 3), the score over patches (Eq. 4) and the score of gated attention pooling over segments
    (condition C).  A softmax does not change when the same number is added to all its inputs, so such a bias
    cannot change any output.

    What it supports.  The training of Sec. III can reach every parameter that takes part in the computation,
    also when the batch holds a short bag and a flagged electrode.  The parameter counts of the paper (Sec. II:
    123,155 for 64 electrodes) count trainable parameters and so include the inert biases.  Eqs. (3)-(4) are
    written without a bias, which loses nothing.

    Notes
    -----
    Rate logits that are not trainable (``D_nophase``, ``x_sharedphase``) are not examined.
    """
    # the bias of a score that only enters a softmax over the same axis cancels (softmax is shift invariant); its
    # gradient is zero up to rounding by construction, in the v3-stage implementation as here
    inert = {'encoder.channel_score.bias', 'encoder.patch_score.bias', 'att_w.bias'}
    for cond in ALL:
        torch.manual_seed(0)
        m = P.build(cond, channels=62, sfreq=200).train()      # training mode: dropout on
        x, inst, chan, tt = inputs()                           # x: (3, 7, 62, 400)
        m(x, inst, chan, tt).sum().backward()
        # names of trainable, non-inert parameters whose gradient is absent, not finite, or zero everywhere
        missing = [n for n, p in m.named_parameters() if p.requires_grad and n not in inert
                   and (p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0)]
        assert not missing, (cond, missing)
        # the inert biases that this variant has (att_w.bias exists in C_attention only)
        for n in inert & {k for k, _ in m.named_parameters()}:
            assert float(dict(m.named_parameters())[n].grad.abs().max()) < 1e-5, (cond, n)
    print(f'ok   test_gradients_reach_every_parameter (all {len(ALL)} variants; the softmax-score biases are inert by construction)')


def parameter_table():
    """Print the trainable parameters of the five study conditions for the Jin configuration.

    This is not a test: nothing is asserted.  One line is printed per condition of ``MATRIX`` for 128 electrodes
    at 128 Hz.

    Notes
    -----
    The paper prints the counts for the 64 electrodes of the auditory dataset: 123,155 for full PatchMIL, 75,344
    of them in the aggregator (Sec. II), and 2,257 for EEGNet (Sec. III).  This function does not print them.
    ``P.count_parameters(P.build(cond, channels=64, sfreq=128))`` returns 123,155 for ``A_full``, 47,811 for
    ``B_mean`` (the difference is 75,344) and 2,257 for ``E_eegnet``; this was checked when this edition was
    written.
    """
    rows = []
    # one entry: label -> (electrodes E, sampling rate in Hz)
    for name, (c, sf) in {'Jin (128 electrodes, 128 Hz)': (128, 128)}.items():
        for cond in MATRIX:
            rows.append(f'   {name:32s} {cond:12s} {P.count_parameters(P.build(cond, channels=c, sfreq=sf)):9,d} trainable parameters')
    print('\n'.join(rows))


if __name__ == '__main__':
    # The tests run in the order of the list in the module docstring.  The first assertion that fails stops the
    # run, so a complete run prints ten "ok" lines and the parameter table.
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
