"""PatchMIL: patch-resolved, phase-aware multiple-instance learning for EEG -- the model and its comparison models.

Commented edition (30 Nov 2026) of ``src/patchmil_v5.py``.  The executable code is identical to the file that
produced every fit reported in the paper (``as_run/revision_v5_architecture/src/patchmil_v5.py``, SHA-256
c056c708...9d0a, stored by each of the 180 fits); only comments and docstrings differ.  ``verify_same_code.py`` at
the top of this package checks this.

What the model does (paper: Sec. II, Fig. 1)
--------------------------------------------
A *bag* is one labelled stretch of EEG, cut into N non-overlapping 2-s *segments* (the instances of
multiple-instance learning).  PatchMIL maps a bag to one logit; the sigmoid of the logit is the probability that
the bag's label is 1.

1. Encoder, inside each segment (``PaperPatchEncoder``; Sec. II-A, Eqs. 1-4).  The segment is cut into 125-ms
   patches.  At EVERY patch, all electrodes attend to one another, and only then are electrodes and patches pooled
   into one segment vector.  The encoder is shared by all segments and adds no code for the position of a patch.
2. Aggregator, across segments (``DualPhaseRelation``; Sec. II-B, Eqs. 5-9).  A classification token and the
   segment vectors exchange information through attention.  Queries and keys are rotated by a phase that depends
   on each token's time in seconds (a rotary position code driven by physical time), at one rate shared by all
   heads and at one learned rate per head.  A content gate scales the attention update of every token.
3. Classifier.  A linear map of the classification token gives the bag logit.

Notation used in the comments
-----------------------------
====  =========================================================  ==========================
B     bags in a batch                                             16 during training
N     segments per bag                                            5
E     electrodes                                                  64 (auditory), 128 (Jin)
L     samples per 2-s segment                                     256 at 128 Hz
P     patches per segment, L / patch_samples                      16 (125 ms = 16 samples)
D     feature width                                               64
H     attention heads of the aggregator                           8, each of width d_h = 8
K     coordinate pairs per head, d_h / 2                          4
====  =========================================================  ==========================

Shapes for one auditory bag (the numbers of Fig. 1)::

    x (N, E, L) = (5, 64, 256)
      -> patch embedding             (E, P, D) = (64, 16, 64)   per segment
      -> temporal patch mixing x2    (E, P, D) = (64, 16, 64)
      -> electrode relation          (P, E, D) = (16, 64, 64)   attention over electrodes at each patch
      -> pooling over electrodes     (P, D)    = (16, 64)
      -> pooling over patches        z_i in R^64
    [c; z_1 ... z_5] (6, 64) -> 2 gated relation blocks -> c -> linear map -> logit

Conditions of the study (Sec. III; ``CONDITIONS`` at the end of this file)
--------------------------------------------------------------------------
A  full PatchMIL
B  the aggregator replaced by mean pooling of the segment vectors
C  the aggregator replaced by gated attention pooling (Ilse et al., 2018)
D  phase ablation: the relation blocks and the gate are kept, the rotary phase is switched off
E  EEGNet-8,2 (Lawhern et al., 2018) with mean pooling of its segment features, as a reference

Trainable parameters (64 / 128 electrodes): A 123,155 / 127,251; B 47,811 / 51,907; C 56,196 / 60,292;
D 123,139 / 127,235; E 2,257 / 3,281.  The aggregator of A accounts for 75,344 of them (A minus B).

Relation to the earlier stage of this project
---------------------------------------------
The full model is the implementation used at the v3 stage (``revision_v3/src/models.py``), unchanged: with
``phase='full', gate=True, aggregator='relation'`` the state dict and the outputs are equal
(``tests/test_patchmil_v5.py``).  This file adds, without changing that computation: a switch for the content
gate; the other aggregators on the same encoder (B, C and a content-only Transformer that is not part of the
study); EEGNet with its temporal kernel exposed; and ``build``, which sets the patch length in samples from the
sampling rate so that a patch always lasts 125 ms.
"""
import math

import torch
from torch import nn

# Names accepted by PatchMIL(aggregator=...).  'transformer' serves the tests only; it is not a study condition.
AGGREGATORS = ('relation', 'mean', 'attention', 'transformer')


class TemporalMix(nn.Module):
    """One residual block of temporal patch mixing (paper Eq. 1).

    Acts along the patch axis of ONE electrode of ONE segment, so the electrode axis and the patch axis are both
    kept.  A depthwise convolution over three neighbouring patches is followed by GELU, a pointwise map and
    dropout; the result is added to the input::

        H <- H + Drop(W_pw * GELU(DW_3 * H))

    The depthwise convolution is zero-padded at the two ends of the segment.  This padding is the only place where
    the encoder can tell an edge patch from an inner one.  Two such blocks give every patch the context of up to
    two patches (250 ms) on either side.

    Parameters
    ----------
    dim : int
        Feature width D.
    dropout : float
        Dropout probability.
    """
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1, groups=dim),   # depthwise: each feature mixes 3 neighbouring patches
            nn.GELU(),
            nn.Conv1d(dim, dim, 1),                          # pointwise: mixes the D features within a patch
            nn.Dropout(dropout),
        )

    def forward(self, h):
        """h: (sequences, D, P), one sequence per electrode of a segment.  Returns the same shape."""
        return h + self.net(h)


class PaperPatchEncoder(nn.Module):
    """Patch-resolved segment encoder: one 2-s segment (E x L) -> one vector z in R^D (paper Sec. II-A).

    Four steps, in this order:

    1. Patch embedding.  A strided convolution (kernel = stride = ``patch_samples``) turns every electrode into
       P patches of D features.  The convolution has one input channel, so one kernel bank serves all electrodes.
    2. Temporal patch mixing (``TemporalMix`` x ``mix_blocks``; Eq. 1).
    3. Electrode relation at each patch (Eq. 2).  A learned embedding of the electrode is added to each token.
       Then, separately at every patch, the E electrode tokens attend to one another through one pre-norm
       Transformer encoder layer.  Because the layer sees one patch at a time, electrodes can be combined
       differently at each patch.  Flagged electrodes are excluded as attention keys.
    4. Pooling (Eqs. 3-4).  A softmax evidence weight over electrodes pools each patch; a softmax weight over
       patches pools the segment; LayerNorm gives z.

    Both pooling weights depend on content alone.  No positional code of the patch is added anywhere, so apart
    from the zero padding in step 2 the vector z does not record at which patch a pattern occurred.

    Parameters
    ----------
    channels : int
        Number of electrodes E.
    dim : int
        Feature width D.
    patch_samples : int
        Samples per patch (16 samples = 125 ms at 128 Hz).
    heads : int
        Attention heads of the electrode-relation layer (4 in the study).
    mix_blocks : int
        Number of ``TemporalMix`` blocks (2 in the study).
    dropout : float
        Dropout probability (0.1 in the study).
    """
    def __init__(self, channels=128, dim=64, patch_samples=16, heads=4, mix_blocks=2, dropout=0.1):
        super().__init__()
        self.channels, self.dim = channels, dim
        # (1) patch embedding: in_channels = 1, so the same kernels are applied to every electrode
        self.patch = nn.Conv1d(1, dim, patch_samples, stride=patch_samples)
        # (2) temporal patch mixing; every block has its own weights
        self.mix = nn.ModuleList([TemporalMix(dim, dropout) for _ in range(mix_blocks)])
        # (3) electrode relation: learned electrode embeddings p_e, initialised from N(0, 0.02^2) ...
        self.channel_embedding = nn.Parameter(torch.randn(channels, dim) * 0.02)
        # ... and one pre-norm Transformer encoder layer (feed-forward width 2D = 128, GELU), shared by all
        # patches and all segments
        self.spatial = nn.TransformerEncoderLayer(
            dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True, activation='gelu')
        # (4) pooling: linear scores w_alpha (over electrodes) and w_beta (over patches), then LayerNorm
        self.channel_score = nn.Linear(dim, 1)
        self.patch_score = nn.Linear(dim, 1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, channel_ok, return_evidence=False):
        """Encode a batch of segments.

        Parameters
        ----------
        x : Tensor, (n, E, L)
            n segments.  ``PatchMIL`` passes the unmasked segments of all bags of a batch at once.
        channel_ok : bool Tensor, (n, E)
            True for electrodes that are not flagged (kappa_e = 1 in the paper).
        return_evidence : bool
            Also return the two pooling weights.

        Returns
        -------
        z : Tensor, (n, D)
            Segment vectors.
        evidence : Tensor, (n, P, E)
            Only if ``return_evidence``: the weight alpha of every electrode at every patch (Eq. 3).
        weight : Tensor, (n, P)
            Only if ``return_evidence``: the weight beta of every patch (Eq. 4).
        """
        n, c, t = x.shape                                  # segments, electrodes E, samples L
        # (1) patch embedding, electrode by electrode: (n*E, 1, L) -> (n*E, D, P)
        h = self.patch(x.reshape(n * c, 1, t))
        # (2) temporal patch mixing along P; shape unchanged (Eq. 1)
        for block in self.mix:
            h = block(h)
        p = h.shape[-1]                                    # patches P
        # (3) electrode relation.  (n*E, D, P) -> (n, E, D, P) -> (n, P, E, D); add p_e to every electrode token
        h = h.reshape(n, c, self.dim, p).permute(0, 3, 1, 2) + self.channel_embedding[None, None]
        # key-padding mask, True = ignore: flagged electrodes are not attended to; (n, E) -> (n*P, E)
        pad = (~channel_ok)[:, None, :].expand(n, p, c).reshape(n * p, c)
        # each patch is its own sequence of E electrode tokens: (n*P, E, D) -> layer -> (n, P, E, D)   (Eq. 2)
        h = self.spatial(h.reshape(n * p, c, self.dim), src_key_padding_mask=pad).reshape(n, p, c, self.dim)
        # (4a) evidence over electrodes: softmax of a linear score, flagged electrodes get weight 0   (Eq. 3)
        evidence = self.channel_score(h).masked_fill(~channel_ok[:, None, :, None], -torch.inf).softmax(dim=2)
        h = (evidence * h).sum(dim=2)                      # u: (n, P, D)                                (Eq. 4)
        # (4b) weight over patches: softmax of a linear score of u                                     (Eq. 4)
        weight = self.patch_score(h).softmax(dim=1)        # beta: (n, P, 1)
        z = self.norm((weight * h).sum(dim=1))             # z = LN(sum_p beta_p u_p): (n, D)
        return (z, evidence.squeeze(-1), weight.squeeze(-1)) if return_evidence else z


class DualPhaseRelation(nn.Module):
    """One gated relation block over the tokens [c; z_1 ... z_N] (paper Sec. II-B, Eqs. 5-9).

    Pre-norm multi-head self-attention in which queries and keys are rotated by a phase that depends on the time
    of the token, as in rotary position encoding (Su et al., 2024), but with time measured in seconds::

        theta_{h,k}(tau) = 2 pi f_k r_{h,k} tau                                                   (Eq. 5)

    Every head has width d_h = dim / heads, that is K = d_h / 2 coordinate pairs.  The frequencies f_k are
    log-spaced from 0.01 to 0.5 cycles per second.  "Dual phase":

    * the first K/2 pairs turn at the shared rate r = 1 in every head, a time axis common to all heads;
    * the other K/2 pairs turn at a rate r_h = 0.25 + 1.75 sigmoid(rho_h) that each head of each block learns,
      the head's own time scale.  rho_h = 0 at the start, so r_h = 1.125; r_h always lies between 0.25 and 2.

    When query and key are rotated by their own times, time enters the attention score only as the DIFFERENCE of
    the two times (Eq. 6).  After attention, a content gate scales, feature by feature, the update a token accepts
    (Eq. 8).  A feed-forward sublayer follows; its update is not gated (Eq. 9).

    Parameters
    ----------
    dim : int
        Token width D.
    heads : int
        Attention heads H.  ``dim / heads`` must be a multiple of 4, so that the coordinate pairs of a head split
        evenly into the shared and the head-specific half.
    dropout : float
        Dropout probability.
    phase : {'full', 'shared', 'none'}
        'full': shared and head-specific rates (condition A).  'shared': every rate fixed at 1 (not a study
        condition).  'none': no rotation at all, so the block has no time encoding (condition D).
    gate : bool
        False removes the content gate; the attention update is then added unscaled (not a study condition).
    """
    def __init__(self, dim=64, heads=8, dropout=0.1, phase='full', gate=True):
        super().__init__()
        assert phase in ('full', 'shared', 'none') and dim % heads == 0 and (dim // heads) % 4 == 0
        self.heads, self.dh, self.phase, self.use_gate = heads, dim // heads, phase, gate
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)   # pre-norm of attention and of the FFN
        self.qkv = nn.Linear(dim, 3 * dim)                 # queries, keys and values in one affine map
        self.proj = nn.Linear(dim, dim)                    # output map W_o of the attention          (Eq. 7)
        # rho_h, one per head; trained only when phase == 'full'.  With phase 'shared' or 'none' it stays at
        # zero and is not counted as a trainable parameter (this is why D has 16 parameters fewer than A).
        self.rate_logits = nn.Parameter(torch.zeros(heads), requires_grad=phase == 'full')
        if gate:
            self.gate = nn.Linear(dim, dim)                # W_g, b_g of the content gate              (Eq. 8)
        # feed-forward sublayer D -> 2D -> D with GELU and dropout after the activation                (Eq. 9)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def rate_multipliers(self):
        """Rates r_{h,k} as a tensor (H, K): 1 for the shared pairs, r_h for the head-specific pairs.

        With phase 'shared' or 'none' every rate is 1 (with 'none' the rates are not used at all).
        """
        pairs = self.dh // 2                               # K coordinate pairs per head
        multiplier = torch.ones(self.heads, pairs, device=self.rate_logits.device)
        if self.phase == 'full':
            # second half of the pairs: bounded learned rate, 0.25 < r_h < 2; one value per head, used by all the
            # head-specific pairs of that head (two pairs in the study, K = 4)
            multiplier[:, pairs // 2:] = (0.25 + 1.75 * self.rate_logits.sigmoid())[:, None]
        return multiplier

    def rotate(self, x, time):
        """Rotate every coordinate pair of ``x`` by the phase of its token (Eq. 5).

        Parameters
        ----------
        x : Tensor, (B, H, tokens, d_h)
            Queries or keys.
        time : Tensor, (B, tokens)
            Time of every token in seconds (the classification token has time 0).

        Returns
        -------
        Tensor, (B, H, tokens, d_h)
            Coordinates (2k, 2k+1) of every token rotated by 2 pi f_k r_{h,k} time.
        """
        if self.phase == 'none':
            return x
        pairs = self.dh // 2
        # f_k: log-spaced from 0.01 to 0.5 cycles per second
        frequency = torch.logspace(math.log10(0.01), math.log10(0.5), pairs, device=x.device, dtype=x.dtype)
        multiplier = self.rate_multipliers().to(x.dtype)   # r_{h,k}: (H, K)
        # angle: (B, 1, tokens, 1) * (1, 1, 1, K) * (1, H, 1, K) -> (B, H, tokens, K)
        angle = (2 * math.pi * time[:, None, :, None].to(x.dtype) * frequency[None, None, None]
                 * multiplier[None, :, None])
        even, odd = x[..., 0::2], x[..., 1::2]             # the two coordinates of every pair: (B, H, tokens, K)
        # plane rotation of each pair, then interleave the two coordinates again: (B, H, tokens, d_h)
        return torch.stack(
            (even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos()), -1).flatten(-2)

    def forward(self, h, valid, time):
        """Update all tokens once.

        Parameters
        ----------
        h : Tensor, (B, 1 + N, D)
            Classification token followed by the segment vectors.
        valid : bool Tensor, (B, 1 + N)
            False for masked segments: they are never attended to, and their own state is set to zero.
        time : Tensor, (B, 1 + N)
            Token times in seconds.

        Returns
        -------
        Tensor, (B, 1 + N, D)
        """
        b, n, d = h.shape                                  # n = 1 + N tokens
        # queries, keys, values from the normalised tokens: (B, n, 3D) -> 3 x (B, H, n, d_h)
        q, k, v = self.qkv(self.norm1(h)).reshape(b, n, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rotate(q, time), self.rotate(k, time)  # rotary phase of physical time; values stay unrotated
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)          # (B, H, n, n)
        # masked tokens get score -inf as keys, so no token attends to them                             (Eq. 6)
        attention = scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(dim=-1)
        # Delta = W_o [heads concatenated], with dropout: (B, H, n, d_h) -> (B, n, D)                   (Eq. 7)
        update = self.dropout(self.proj((attention @ v).transpose(1, 2).reshape(b, n, d)))
        # content gate: sigmoid of an affine map of the token itself (before normalisation) scales, per
        # feature, the attention update the token accepts                                              (Eq. 8)
        h = h + (update * self.gate(h).sigmoid() if self.use_gate else update)
        # feed-forward update on the normalised token; this update is not gated                        (Eq. 9)
        h = h + self.dropout(self.ffn(self.norm2(h)))
        return h * valid[:, :, None]                       # masked tokens carry zeros


class PatchMIL(nn.Module):
    """Patch-resolved segment encoder followed by one of four bag aggregators.

    ``aggregator`` selects how the segment vectors of a bag are combined:

    'relation'
        Full PatchMIL: classification token plus ``blocks`` gated relation blocks (``DualPhaseRelation``), with
        the switches ``phase`` and ``gate``.  Conditions A (phase='full') and D (phase='none').
    'mean'
        Mean of the unmasked segment vectors (condition B).
    'attention'
        Gated attention pooling, a = softmax(w^T (tanh(V z) * sigmoid(U z))) (Ilse et al., 2018; condition C).
    'transformer'
        Classification token plus ``blocks`` standard pre-norm Transformer encoder layers, content only, no
        positional information.  Not a study condition; used by the tests.

    In every case one linear map gives the bag logit.  Each condition has its own encoder weights: the encoder
    DESIGN is shared between conditions, a trained encoder is not.

    Parameters
    ----------
    channels : int
        Electrodes E.
    dim : int
        Feature width D.
    electrode_heads : int
        Heads of the encoder's electrode-relation layer.
    bag_heads : int
        Heads of the aggregator.
    blocks : int
        Number of aggregator blocks ('relation' and 'transformer').
    phase, gate
        Passed to ``DualPhaseRelation`` ('relation' only).
    aggregator : str
        One of ``AGGREGATORS``.
    dropout : float
        Dropout probability.
    patch_samples : int
        Samples per patch.
    mix_blocks : int
        Temporal-mixing blocks of the encoder.
    attention_dim : int
        Width of gated attention pooling ('attention' only).
    """
    def __init__(self, channels=128, dim=64, electrode_heads=4, bag_heads=8, blocks=2, phase='full', gate=True,
                 aggregator='relation', dropout=0.1, patch_samples=16, mix_blocks=2, attention_dim=64):
        super().__init__()
        assert aggregator in AGGREGATORS
        self.aggregator = aggregator
        self.encoder = PaperPatchEncoder(channels, dim, patch_samples, electrode_heads, mix_blocks, dropout)
        if aggregator in ('relation', 'transformer'):
            # learnable classification token c, initialised from N(0, 0.02^2)
            self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        if aggregator == 'relation':
            self.relations = nn.ModuleList(
                [DualPhaseRelation(dim, bag_heads, dropout, phase, gate) for _ in range(blocks)])
        elif aggregator == 'transformer':
            self.relations = nn.ModuleList(
                [nn.TransformerEncoderLayer(dim, bag_heads, 2 * dim, dropout, batch_first=True, norm_first=True,
                                            activation='gelu')
                 for _ in range(blocks)])
        elif aggregator == 'attention':                    # gated attention pooling (Ilse et al. 2018, Eq. 9)
            self.att_v, self.att_u, self.att_w = (
                nn.Linear(dim, attention_dim), nn.Linear(dim, attention_dim), nn.Linear(attention_dim, 1))
        self.classifier = nn.Linear(dim, 1)

    def instance_embeddings(self, x, instance_ok, channel_ok, identical_instances=False):
        """Encode the segments of a batch of bags.

        Only unmasked segments are passed through the encoder; the vectors of masked segments stay zero.

        Parameters
        ----------
        x : Tensor, (B, N, E, L)
        instance_ok : bool Tensor, (B, N)
            True for unmasked segments (m_i = 1 in the paper).
        channel_ok : bool Tensor, (B, E)
            True for unflagged electrodes.
        identical_instances : bool
            Shortcut for bags whose segments are all the same input: only the first segment is encoded and its
            vector is repeated.  No fit of this study passes it.  The argument comes from the v3-stage
            implementation (``revision_v3/src/models.py``), where it served a constant-content control; here one
            test uses it (``test_bag_length_is_visible_without_eeg``).

        Returns
        -------
        Tensor, (B, N, D)
        """
        b, n, c, t = x.shape
        d = self.encoder.dim
        if identical_instances:
            z0 = self.encoder(x[:, 0], channel_ok)
            return z0[:, None, :].expand(b, n, -1) * instance_ok[:, :, None]
        z = x.new_zeros(b * n, d)
        flat = instance_ok.reshape(-1)                     # (B*N,) which segments to encode
        ok = channel_ok[:, None, :].expand(b, n, c).reshape(b * n, c)   # electrode flags repeated per segment
        z[flat] = self.encoder(x.reshape(b * n, c, t)[flat], ok[flat]).to(z.dtype)
        return z.reshape(b, n, d)

    def forward(self, x, instance_ok, channel_ok, time, identical_instances=False):
        """Bag logits.

        Parameters
        ----------
        x : Tensor, (B, N, E, L)
            Bags of segments, already normalised: per-electrode z-score within each bag, done before the model
            (``data_jin.load`` for Jin; ``mmn_bags.py``, which wrote the cache, for the auditory dataset).
        instance_ok : bool Tensor, (B, N)
            True for unmasked segments.
        channel_ok : bool Tensor, (B, E)
            True for unflagged electrodes.
        time : Tensor, (B, N)
            Midpoint of every segment in seconds relative to the labelled event (auditory bags: -7, -5, -3,
            -1, +1; Jin bags: -10, -8, -6, -4, -2).  Used by the 'relation' aggregator only.
        identical_instances : bool
            See ``instance_embeddings``.

        Returns
        -------
        Tensor, (B,)
            One logit per bag.
        """
        b = x.shape[0]
        z = self.instance_embeddings(x, instance_ok, channel_ok, identical_instances)   # (B, N, D)
        if self.aggregator == 'mean':                      # condition B: mean over the unmasked segments
            w = instance_ok.to(z.dtype)
            return self.classifier((z * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)).squeeze(-1)
        if self.aggregator == 'attention':                 # condition C: gated attention weights over segments
            a = (self.att_w(torch.tanh(self.att_v(z)) * torch.sigmoid(self.att_u(z))).squeeze(-1)
                 .masked_fill(~instance_ok, -torch.inf).softmax(dim=1))
            return self.classifier((a[:, :, None] * z).sum(1)).squeeze(-1)
        # token sequences: prepend the classification token c -> (B, 1 + N, D); c is always valid
        h = torch.cat((self.cls.expand(b, -1, -1), z.to(self.cls.dtype)), dim=1)
        valid = torch.cat((torch.ones(b, 1, dtype=torch.bool, device=x.device), instance_ok), dim=1)
        if self.aggregator == 'transformer':
            for layer in self.relations:
                h = layer(h, src_key_padding_mask=~valid)
            return self.classifier(h[:, 0]).squeeze(-1)
        # 'relation': the classification token sits at time 0, the origin of the time axis
        tt = torch.cat((time.new_zeros(b, 1), time), dim=1)
        for relation in self.relations:
            h = relation(h, valid, tt)
        return self.classifier(h[:, 0]).squeeze(-1)        # logit from the classification token


# ------------------------------------------------------------------------------------------------- EEGNet
class EEGNetEncoder(nn.Module):
    """EEGNet-8,2 up to the flatten layer (Lawhern et al., 2018; reference implementation arl-eegmodels EEGNet()).

    Block 1: temporal convolution (F1 = 8 filters) and batch normalisation, then a depthwise spatial convolution
    over all electrodes (depth multiplier D = 2), batch normalisation, ELU, average pooling by 4 and dropout.
    Block 2: separable convolution (depthwise temporal kernel of 16 samples, then pointwise to F2 = 16), batch
    normalisation, ELU, average pooling by 8 and dropout.

    The temporal kernel is a parameter; ``build`` sets it to half the sampling rate, that is half a second (64
    samples at 128 Hz), as in Lawhern et al.  Batch normalisation uses the Keras defaults of the reference
    (momentum 0.99, which is 0.01 in PyTorch's convention; epsilon 1e-3).  The max-norm constraint of the
    depthwise spatial filter (1.0) is applied by ``EEGNetBag.apply_max_norm`` after every optimiser step.

    With the 4 x 8 = 32-fold pooling a 2-s segment of 256 samples becomes 8 time bins of 250 ms, so the output
    has F2 x 8 = 128 features per segment.
    """
    def __init__(self, channels=128, samples=256, f1=8, d=2, f2=16, kernel=64, dropout=0.25):
        super().__init__()
        bn = dict(momentum=0.01, eps=1e-3)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel), padding='same', bias=False), nn.BatchNorm2d(f1, **bn),      # temporal
            nn.Conv2d(f1, f1 * d, (channels, 1), groups=f1, bias=False), nn.BatchNorm2d(f1 * d, **bn),  # spatial
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, 16), padding='same', groups=f1 * d, bias=False),   # separable: depthwise
            nn.Conv2d(f1 * d, f2, 1, bias=False),                                            # ... then pointwise
            nn.BatchNorm2d(f2, **bn), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        self.out_dim = f2 * (samples // 32)                # features per segment after both poolings

    def forward(self, x):
        """x: (segments, E, L).  Returns (segments, out_dim)."""
        return self.block2(self.block1(x[:, None])).flatten(1)


class EEGNetBag(nn.Module):
    """Condition E: EEGNet segment encoder, mean pooling over the unmasked segments, one logit.

    The reference EEGNet ends in Dense(2) + softmax with a max-norm of 0.25 on each class unit, so the weight of
    its log-odds, w1 - w0, has norm up to 0.5.  One sigmoid logit whose weight norm is capped at 0.5 spans exactly
    that function class.  (The v3 stage of this project capped the single logit at 0.25, half that range.)
    """
    CLASSIFIER_MAX_NORM = 0.5

    def __init__(self, channels=128, samples=256, kernel=64, dropout=0.25):
        super().__init__()
        self.encoder = EEGNetEncoder(channels, samples, kernel=kernel, dropout=dropout)
        self.classifier = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, x, instance_ok, channel_ok, time, identical_instances=False):
        """Same interface as ``PatchMIL.forward``; ``time`` and ``identical_instances`` are not used.

        Returns a tensor (B,) with one logit per bag.
        """
        b, n, c, t = x.shape
        x = x * channel_ok[:, None, :, None]               # flagged electrodes carry zeros
        z = x.new_zeros(b * n, self.encoder.out_dim)
        flat = instance_ok.reshape(-1)
        z[flat] = self.encoder(x.reshape(b * n, c, t)[flat]).to(z.dtype)   # encode the unmasked segments only
        z = z.reshape(b, n, -1)                            # (B, N, out_dim)
        w = instance_ok.to(z.dtype)
        w = w / w.sum(dim=1, keepdim=True)                 # mean over the unmasked segments, as in condition B
        return self.classifier((w[:, :, None] * z).sum(dim=1)).squeeze(-1)

    @torch.no_grad()
    def apply_max_norm(self):
        """Rescale the depthwise spatial filters (norm at most 1.0) and the classifier weight (at most 0.5).

        Called by the training loop after every optimiser step, as the max-norm constraints of the reference
        implementation are.
        """
        for weight, limit in ((self.encoder.block1[2].weight, 1.0), (self.classifier.weight, self.CLASSIFIER_MAX_NORM)):
            norm = weight.flatten(1).norm(dim=1).clamp_min(1e-12)          # norm of every output unit
            weight.mul_((norm.clamp(max=limit) / norm).reshape(-1, *([1] * (weight.dim() - 1))))


# ----------------------------------------------------------------------------------------------- conditions
# The study uses A-E (RUN_MATRIX_MMN.json, RUN_MATRIX_JIN.json).  The variants whose names start with "x_" exist
# for the tests (random inputs).  No fit of the study uses them: they are NOT part of the study.
CONDITIONS = {
    'A_full':      dict(family='patchmil', aggregator='relation', phase='full', gate=True),    # full PatchMIL
    'B_mean':      dict(family='patchmil', aggregator='mean'),                                 # aggregator -> mean pooling
    'C_attention': dict(family='patchmil', aggregator='attention'),                            # aggregator -> gated attention pooling
    'D_nophase':   dict(family='patchmil', aggregator='relation', phase='none', gate=True),    # phase ablation: no time encoding
    'E_eegnet':    dict(family='eegnet'),                                                      # EEGNet reference, mean pooling
    'x_sharedphase': dict(family='patchmil', aggregator='relation', phase='shared', gate=True),   # not in the study
    'x_nogate':      dict(family='patchmil', aggregator='relation', phase='full', gate=False),   # not in the study
    'x_transformer': dict(family='patchmil', aggregator='transformer'),                          # not in the study
}


def build(condition, channels, sfreq, instance_s=2.0, patch_ms=125.0, **overrides):
    """Build the model of a condition for a dataset.

    Parameters
    ----------
    condition : str
        A key of ``CONDITIONS``.
    channels : int
        Number of electrodes.
    sfreq : float
        Sampling rate in Hz.
    instance_s : float
        Length of a segment in seconds.
    patch_ms : float
        Length of a patch in milliseconds.  The patch must be a whole number of samples (125 ms is 16 samples at
        128 Hz and 32 samples at 256 Hz) and the segment a whole number of patches; otherwise the assertion fails.
    **overrides
        Replace or add settings of the condition; they are passed on to ``PatchMIL`` (for example ``blocks=1``)
        and have no effect on EEGNet.  No call in the study code or in the tests passes any.

    Returns
    -------
    PatchMIL or EEGNetBag
        EEGNet gets a temporal kernel of ``sfreq / 2`` samples.
    """
    cfg = dict(CONDITIONS[condition])
    cfg.update(overrides)
    family = cfg.pop('family')
    samples = int(round(instance_s * sfreq))
    if family == 'eegnet':
        return EEGNetBag(channels=channels, samples=samples, kernel=int(round(sfreq / 2)))
    patch = patch_ms * sfreq / 1000.0
    assert abs(patch - round(patch)) < 1e-9 and samples % round(patch) == 0, f'125-ms patches need an integer number of samples ({patch} at {sfreq} Hz)'
    return PatchMIL(channels=channels, patch_samples=int(round(patch)), **cfg)


def count_parameters(model):
    """Number of trainable parameters (the count reported in the paper)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
