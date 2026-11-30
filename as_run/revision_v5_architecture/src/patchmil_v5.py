"""PDF-specified reconstruction of PatchMIL with documented implementation choices (revision v5), and the
matched comparison models of the v5 study.

Provenance.  Only the four-page PDF of the group's manuscript is available; the original code, configurations
and checkpoints are not.  This file REUSES implementation C (revision_v3/src/models.py, the source-order
reconstruction used in v3/v4) unchanged for the full model and adds, without changing C's computation:
  1. a switch for the content gate (C already had phase full / shared / none; none = condition D);
  2. bag aggregators on the SAME patch-resolved segment encoder: masked mean (condition B) and gated attention
     pooling of Ilse et al. 2018 (condition C, the same pooling as v3's EEGNet condition E), plus a content-only
     Transformer aggregator that is not part of the frozen v5 matrix;
  3. EEGNet-8,2 with masked mean bag pooling (condition E), copied from C with the temporal kernel exposed so that
     it can be set to half the sampling rate of each dataset, and the single logit capped at 0.5 (see EEGNetBag);
  4. arbitrary electrode counts, patch lengths in samples and numbers of instances (masks).
With phase='full', gate=True, aggregator='relation' the state dict and the outputs equal C's; EEGNet at 128 Hz
equals C's EEGNetBag (tests/test_patchmil_v5.py).  ARCHITECTURE_FIDELITY.md maps every operation to the PDF and
lists every reconstruction choice.

Order of operations (manuscript Sec. 2.1-2.3, Fig. 1), shapes for B bags, N instances, E electrodes, S samples
per 2-s instance, P = S / patch_samples patches, D = 64:
  x (B, N, E, S) -> per electrode strided Conv1d -> (B*N*E, D, P)          patch embedding
  -> TemporalMix x2 along P (electrode and patch axes kept) -> (B*N*E, D, P) temporal patch mixing
  -> + electrode embedding -> TransformerEncoderLayer over E for every (instance, patch) -> (B*N*P, E, D)
                                                                             electrode relations, 4 heads
  -> softmax evidence over E -> (B*N, P, D)                                  learned electrode pooling
  -> softmax weights over P -> LayerNorm -> z (B*N, D)                       temporal patch pooling
  -> [CLS ; z_1..z_N] -> 2 gated dual-phase relation blocks (8 heads) -> CLS -> linear -> logit
"""
import math

import torch
from torch import nn

AGGREGATORS = ('relation', 'mean', 'attention', 'transformer')


class TemporalMix(nn.Module):
    """Lightweight mixing along the patch axis of ONE electrode (depthwise 3-tap conv + pointwise), residual."""
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(dim, dim, 3, padding=1, groups=dim), nn.GELU(), nn.Conv1d(dim, dim, 1), nn.Dropout(dropout))

    def forward(self, h):                                   # (sequences, dim, patches)
        return h + self.net(h)


class PaperPatchEncoder(nn.Module):
    """2-s instance (electrodes x samples) -> one embedding, in the manuscript's order (identical to C)."""
    def __init__(self, channels=128, dim=64, patch_samples=16, heads=4, mix_blocks=2, dropout=0.1):
        super().__init__()
        self.channels, self.dim = channels, dim
        self.patch = nn.Conv1d(1, dim, patch_samples, stride=patch_samples)
        self.mix = nn.ModuleList([TemporalMix(dim, dropout) for _ in range(mix_blocks)])
        self.channel_embedding = nn.Parameter(torch.randn(channels, dim) * 0.02)
        self.spatial = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True, activation='gelu')
        self.channel_score = nn.Linear(dim, 1)
        self.patch_score = nn.Linear(dim, 1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, channel_ok, return_evidence=False):
        n, c, t = x.shape
        h = self.patch(x.reshape(n * c, 1, t))
        for block in self.mix:
            h = block(h)
        p = h.shape[-1]
        h = h.reshape(n, c, self.dim, p).permute(0, 3, 1, 2) + self.channel_embedding[None, None]
        pad = (~channel_ok)[:, None, :].expand(n, p, c).reshape(n * p, c)
        h = self.spatial(h.reshape(n * p, c, self.dim), src_key_padding_mask=pad).reshape(n, p, c, self.dim)
        evidence = self.channel_score(h).masked_fill(~channel_ok[:, None, :, None], -torch.inf).softmax(dim=2)
        h = (evidence * h).sum(dim=2)
        weight = self.patch_score(h).softmax(dim=1)
        z = self.norm((weight * h).sum(dim=1))
        return (z, evidence.squeeze(-1), weight.squeeze(-1)) if return_evidence else z


class DualPhaseRelation(nn.Module):
    """Gated relation block over [CLS; instances] with rotary physical-time phase (identical to C when gate=True).

    Half of the rotary coordinate pairs use fixed shared rates (shared phase); the other half are multiplied by a
    bounded rate learned per head (head-specific phase).  phase='none': no rotation; phase='shared': every
    multiplier fixed at 1.  gate=False removes the content gate (w/o Gate): the update is added unmodulated.
    """
    def __init__(self, dim=64, heads=8, dropout=0.1, phase='full', gate=True):
        super().__init__()
        assert phase in ('full', 'shared', 'none') and dim % heads == 0 and (dim // heads) % 4 == 0
        self.heads, self.dh, self.phase, self.use_gate = heads, dim // heads, phase, gate
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rate_logits = nn.Parameter(torch.zeros(heads), requires_grad=phase == 'full')
        if gate:
            self.gate = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def rate_multipliers(self):
        pairs = self.dh // 2
        multiplier = torch.ones(self.heads, pairs, device=self.rate_logits.device)
        if self.phase == 'full':
            multiplier[:, pairs // 2:] = (0.25 + 1.75 * self.rate_logits.sigmoid())[:, None]
        return multiplier

    def rotate(self, x, time):
        if self.phase == 'none':
            return x
        pairs = self.dh // 2
        frequency = torch.logspace(math.log10(0.01), math.log10(0.5), pairs, device=x.device, dtype=x.dtype)   # cycles per second
        multiplier = self.rate_multipliers().to(x.dtype)
        angle = 2 * math.pi * time[:, None, :, None].to(x.dtype) * frequency[None, None, None] * multiplier[None, :, None]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos()), -1).flatten(-2)

    def forward(self, h, valid, time):
        b, n, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).reshape(b, n, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rotate(q, time), self.rotate(k, time)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        attention = scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(dim=-1)
        update = self.dropout(self.proj((attention @ v).transpose(1, 2).reshape(b, n, d)))
        h = h + (update * self.gate(h).sigmoid() if self.use_gate else update)
        h = h + self.dropout(self.ffn(self.norm2(h)))
        return h * valid[:, :, None]


class PatchMIL(nn.Module):
    """Patch-resolved segment encoder + one of four bag aggregators.

    aggregator='relation'    manuscript model: CLS + `blocks` gated dual-phase relation blocks (phase, gate switches)
    aggregator='mean'        MeanMIL: masked average of the instance embeddings
    aggregator='attention'   AttentionMIL: gated attention pooling a = softmax(w^T (tanh(V z) * sigmoid(U z))) (Ilse et al. 2018)
    aggregator='transformer' TransformerMIL: CLS + `blocks` standard pre-norm Transformer encoder layers, no
                             positional information (content only)
    """
    def __init__(self, channels=128, dim=64, electrode_heads=4, bag_heads=8, blocks=2, phase='full', gate=True, aggregator='relation',
                 dropout=0.1, patch_samples=16, mix_blocks=2, attention_dim=64):
        super().__init__()
        assert aggregator in AGGREGATORS
        self.aggregator = aggregator
        self.encoder = PaperPatchEncoder(channels, dim, patch_samples, electrode_heads, mix_blocks, dropout)
        if aggregator in ('relation', 'transformer'):
            self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        if aggregator == 'relation':
            self.relations = nn.ModuleList([DualPhaseRelation(dim, bag_heads, dropout, phase, gate) for _ in range(blocks)])
        elif aggregator == 'transformer':
            self.relations = nn.ModuleList([nn.TransformerEncoderLayer(dim, bag_heads, 2 * dim, dropout, batch_first=True, norm_first=True, activation='gelu')
                                            for _ in range(blocks)])
        elif aggregator == 'attention':                                               # gated attention (Ilse et al. 2018, Eq. 9)
            self.att_v, self.att_u, self.att_w = nn.Linear(dim, attention_dim), nn.Linear(dim, attention_dim), nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(dim, 1)

    def instance_embeddings(self, x, instance_ok, channel_ok, identical_instances=False):
        b, n, c, t = x.shape
        d = self.encoder.dim
        if identical_instances:
            z0 = self.encoder(x[:, 0], channel_ok)
            return z0[:, None, :].expand(b, n, -1) * instance_ok[:, :, None]
        z = x.new_zeros(b * n, d)
        flat = instance_ok.reshape(-1)
        ok = channel_ok[:, None, :].expand(b, n, c).reshape(b * n, c)
        z[flat] = self.encoder(x.reshape(b * n, c, t)[flat], ok[flat]).to(z.dtype)
        return z.reshape(b, n, d)

    def forward(self, x, instance_ok, channel_ok, time, identical_instances=False):
        """x (bags, instances, electrodes, samples); instance_ok (bags, instances); channel_ok (bags, electrodes);
        time (bags, instances): instance position in seconds.  identical_instances: only for the constant-content
        control (every instance of a bag is the same input; one is encoded and repeated)."""
        b = x.shape[0]
        z = self.instance_embeddings(x, instance_ok, channel_ok, identical_instances)
        if self.aggregator == 'mean':
            w = instance_ok.to(z.dtype)
            return self.classifier((z * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)).squeeze(-1)
        if self.aggregator == 'attention':
            a = self.att_w(torch.tanh(self.att_v(z)) * torch.sigmoid(self.att_u(z))).squeeze(-1).masked_fill(~instance_ok, -torch.inf).softmax(dim=1)
            return self.classifier((a[:, :, None] * z).sum(1)).squeeze(-1)
        h = torch.cat((self.cls.expand(b, -1, -1), z.to(self.cls.dtype)), dim=1)
        valid = torch.cat((torch.ones(b, 1, dtype=torch.bool, device=x.device), instance_ok), dim=1)
        if self.aggregator == 'transformer':
            for layer in self.relations:
                h = layer(h, src_key_padding_mask=~valid)
            return self.classifier(h[:, 0]).squeeze(-1)
        tt = torch.cat((time.new_zeros(b, 1), time), dim=1)                          # the classification token sits at time 0
        for relation in self.relations:
            h = relation(h, valid, tt)
        return self.classifier(h[:, 0]).squeeze(-1)


# ------------------------------------------------------------------------------------------------- EEGNet
class EEGNetEncoder(nn.Module):
    """EEGNet-8,2 (Lawhern et al. 2018; reference implementation arl-eegmodels EEGNet()) up to the flatten layer,
    identical to C except that the temporal kernel is a parameter: half the sampling rate (64 samples at 128 Hz).
    Keras BatchNormalization defaults (momentum 0.99, epsilon 1e-3); max-norm of the depthwise filter (1.0) applied
    by `apply_max_norm` after every optimiser step (the classifier cap is set in EEGNetBag)."""
    def __init__(self, channels=128, samples=256, f1=8, d=2, f2=16, kernel=64, dropout=0.25):
        super().__init__()
        bn = dict(momentum=0.01, eps=1e-3)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel), padding='same', bias=False), nn.BatchNorm2d(f1, **bn),
            nn.Conv2d(f1, f1 * d, (channels, 1), groups=f1, bias=False), nn.BatchNorm2d(f1 * d, **bn),
            nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, 16), padding='same', groups=f1 * d, bias=False), nn.Conv2d(f1 * d, f2, 1, bias=False),
            nn.BatchNorm2d(f2, **bn), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        self.out_dim = f2 * (samples // 32)

    def forward(self, x):                                                             # (instances, electrodes, samples)
        return self.block2(self.block1(x[:, None])).flatten(1)


class EEGNetBag(nn.Module):
    """Condition E: EEGNet segment encoder + masked mean bag pooling + one max-norm logit.

    The reference EEGNet has Dense(2) + softmax with max_norm(0.25) on each class unit, so its log-odds weight
    w1 - w0 has norm up to 0.5.  One sigmoid logit whose weight norm is capped at 0.5 spans exactly that function
    class (v5 choice; C capped the single logit at 0.25, half the reference's range)."""
    CLASSIFIER_MAX_NORM = 0.5
    def __init__(self, channels=128, samples=256, kernel=64, dropout=0.25):
        super().__init__()
        self.encoder = EEGNetEncoder(channels, samples, kernel=kernel, dropout=dropout)
        self.classifier = nn.Linear(self.encoder.out_dim, 1)

    def forward(self, x, instance_ok, channel_ok, time, identical_instances=False):
        b, n, c, t = x.shape
        x = x * channel_ok[:, None, :, None]                                          # flagged channels carry zeros
        z = x.new_zeros(b * n, self.encoder.out_dim)
        flat = instance_ok.reshape(-1)
        z[flat] = self.encoder(x.reshape(b * n, c, t)[flat]).to(z.dtype)
        z = z.reshape(b, n, -1)
        w = instance_ok.to(z.dtype)
        w = w / w.sum(dim=1, keepdim=True)
        return self.classifier((w[:, :, None] * z).sum(dim=1)).squeeze(-1)

    @torch.no_grad()
    def apply_max_norm(self):
        for weight, limit in ((self.encoder.block1[2].weight, 1.0), (self.classifier.weight, self.CLASSIFIER_MAX_NORM)):
            norm = weight.flatten(1).norm(dim=1).clamp_min(1e-12)
            weight.mul_((norm.clamp(max=limit) / norm).reshape(-1, *([1] * (weight.dim() - 1))))


# ----------------------------------------------------------------------------------------------- conditions
# The frozen v5 matrix uses A-E (RUN_MATRIX.json).  The other variants exist for the tests and for completeness of
# the manuscript's ablation list; they are NOT part of the frozen matrix.
CONDITIONS = {
    'A_full':      dict(family='patchmil', aggregator='relation', phase='full', gate=True),    # full reconstructed PatchMIL
    'B_mean':      dict(family='patchmil', aggregator='mean'),                                 # same encoder, masked mean pooling
    'C_attention': dict(family='patchmil', aggregator='attention'),                            # same encoder, gated attention-MIL pooling
    'D_nophase':   dict(family='patchmil', aggregator='relation', phase='none', gate=True),    # same relation blocks, phase disabled
    'E_eegnet':    dict(family='eegnet'),                                                      # EEGNet encoder, masked mean pooling
    'x_sharedphase': dict(family='patchmil', aggregator='relation', phase='shared', gate=True),   # not in the matrix
    'x_nogate':      dict(family='patchmil', aggregator='relation', phase='full', gate=False),   # not in the matrix
    'x_transformer': dict(family='patchmil', aggregator='transformer'),                          # not in the matrix
}


def build(condition, channels, sfreq, instance_s=2.0, patch_ms=125.0, **overrides):
    """Build a condition for a dataset with `channels` electrodes sampled at `sfreq` Hz.  Patch length in samples =
    patch_ms * sfreq / 1000 (must be an integer: 125 ms is 16 samples at 128 Hz, 32 at 256 Hz); EEGNet's temporal
    kernel = sfreq / 2 samples."""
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
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
