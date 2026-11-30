"""The five frozen neural conditions of revision v3.

A  patchmil_full     PatchMIL in the order stated by the supplied paper, shared + head-specific phase
B  patchmil_nophase  the same network with all phase encoding disabled
C  patchmil_shared   the same network with the shared phase only
D  eegnet_mean       EEGNet-8,2 segment encoder, masked mean pooling over the bag
E  eegnet_gated      the same EEGNet encoder, gated-attention pooling over the bag

PatchMIL order (supplied paper, Sec. 2 and Fig. 1):
  bag -> non-overlapping 2-s instances -> per-electrode 125-ms patch embedding -> temporal patch mixing with
  the electrode and patch axes retained -> electrode relations independently within each patch -> learned
  electrode pooling -> temporal patch pooling -> classification token + two gated dual-phase relation blocks
  -> classifier.
The earlier implementation (reference/deep.py of the Jin_Research_20261115 project) applies temporal mixing
AFTER electrode pooling; it is left untouched and is not this model.  MODEL_IMPLEMENTATION_MAP.md lists every
operation, where it comes from and every choice the paper leaves open.

"Phase" here is the position of a 2-s instance inside the bag, in seconds before the probe.  It is the same
for every probe, carries no information about session or block time, and is not EEG oscillatory phase.
"""
import math

import torch
from torch import nn

CONDITIONS = ('patchmil_full', 'patchmil_nophase', 'patchmil_shared', 'eegnet_mean', 'eegnet_gated')


# ------------------------------------------------------------------------------------------------ PatchMIL
class TemporalMix(nn.Module):
    """Lightweight mixing along the patch axis of ONE electrode (depthwise 3-tap conv + pointwise), residual."""
    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(dim, dim, 3, padding=1, groups=dim), nn.GELU(), nn.Conv1d(dim, dim, 1), nn.Dropout(dropout))

    def forward(self, h):                                   # (sequences, dim, patches)
        return h + self.net(h)


class PaperPatchEncoder(nn.Module):
    """2-s instance (channels x samples) -> one embedding, in the paper's order."""
    def __init__(self, channels=128, dim=64, patch_samples=16, heads=4, mix_blocks=2, dropout=0.1):
        super().__init__()
        self.channels, self.dim = channels, dim
        self.patch = nn.Conv1d(1, dim, patch_samples, stride=patch_samples)          # 125-ms patches, one electrode at a time
        self.mix = nn.ModuleList([TemporalMix(dim, dropout) for _ in range(mix_blocks)])
        self.channel_embedding = nn.Parameter(torch.randn(channels, dim) * 0.02)
        self.spatial = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True, activation='gelu')
        self.channel_score = nn.Linear(dim, 1)
        self.patch_score = nn.Linear(dim, 1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, channel_ok, return_evidence=False):
        n, c, t = x.shape                                                             # instances, electrodes, samples
        h = self.patch(x.reshape(n * c, 1, t))                                        # (n*c, dim, patches): patch embedding
        for block in self.mix:                                                        # temporal patch mixing, electrode axis retained
            h = block(h)
        p = h.shape[-1]
        h = h.reshape(n, c, self.dim, p).permute(0, 3, 1, 2) + self.channel_embedding[None, None]   # (n, patches, electrodes, dim)
        pad = (~channel_ok)[:, None, :].expand(n, p, c).reshape(n * p, c)
        h = self.spatial(h.reshape(n * p, c, self.dim), src_key_padding_mask=pad).reshape(n, p, c, self.dim)   # relations inside each patch
        evidence = self.channel_score(h).masked_fill(~channel_ok[:, None, :, None], -torch.inf).softmax(dim=2)
        h = (evidence * h).sum(dim=2)                                                 # learned electrode pooling -> (n, patches, dim)
        weight = self.patch_score(h).softmax(dim=1)
        z = self.norm((weight * h).sum(dim=1))                                        # temporal patch pooling -> (n, dim)
        return (z, evidence.squeeze(-1)) if return_evidence else z


class DualPhaseRelation(nn.Module):
    """Gated relation block over the instances of a bag with rotary physical-time phase.

    Carried over from the existing PhysicalTimeRelation (deep.py): half of the rotary coordinate pairs use
    fixed shared rates (the shared phase); the other half are multiplied by a bounded rate learned per head
    (the head-specific phase).  phase='none' applies no rotation; phase='shared' fixes every multiplier at 1.
    """
    def __init__(self, dim=64, heads=8, dropout=0.1, phase='full'):
        super().__init__()
        assert phase in ('full', 'shared', 'none') and dim % heads == 0 and (dim // heads) % 4 == 0
        self.heads, self.dh, self.phase = heads, dim // heads, phase
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.rate_logits = nn.Parameter(torch.zeros(heads), requires_grad=phase == 'full')
        self.gate = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(dropout)

    def rotate(self, x, time):
        if self.phase == 'none':
            return x
        pairs = self.dh // 2
        frequency = torch.logspace(math.log10(0.01), math.log10(0.5), pairs, device=x.device, dtype=x.dtype)   # cycles per second
        multiplier = torch.ones(self.heads, pairs, device=x.device, dtype=x.dtype)
        if self.phase == 'full':
            multiplier[:, pairs // 2:] = (0.25 + 1.75 * self.rate_logits.sigmoid())[:, None].to(x.dtype)
        angle = 2 * math.pi * time[:, None, :, None].to(x.dtype) * frequency[None, None, None] * multiplier[None, :, None]
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos()), -1).flatten(-2)

    def forward(self, h, valid, time):
        b, n, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).reshape(b, n, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rotate(q, time), self.rotate(k, time)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        attention = scores.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(dim=-1)
        update = (attention @ v).transpose(1, 2).reshape(b, n, d)
        h = h + self.dropout(self.proj(update)) * self.gate(h).sigmoid()              # content gate on the relational update
        h = h + self.dropout(self.ffn(self.norm2(h)))
        return h * valid[:, :, None]


class PatchMIL(nn.Module):
    def __init__(self, channels=128, dim=64, electrode_heads=4, bag_heads=8, blocks=2, phase='full', dropout=0.1,
                 patch_samples=16, mix_blocks=2):
        super().__init__()
        self.encoder = PaperPatchEncoder(channels, dim, patch_samples, electrode_heads, mix_blocks, dropout)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.relations = nn.ModuleList([DualPhaseRelation(dim, bag_heads, dropout, phase) for _ in range(blocks)])
        self.classifier = nn.Linear(dim, 1)

    def forward(self, x, instance_ok, channel_ok, time, identical_instances=False):
        """x (bags, instances, channels, samples); instance_ok (bags, instances); channel_ok (bags, channels);
        time (bags, instances): midpoint of each instance in seconds relative to the probe (negative).
        identical_instances: only for the constant-content control, where every instance of a bag is the same
        input; one instance per bag is encoded and repeated (the same result in evaluation mode, 1/n of the cost)."""
        b, n, c, t = x.shape
        if identical_instances:
            z = self.encoder(x[:, 0], channel_ok)[:, None, :].expand(b, n, -1) * instance_ok[:, :, None]
        else:
            z = x.new_zeros(b * n, self.cls.shape[-1])
            flat = instance_ok.reshape(-1)
            ok = channel_ok[:, None, :].expand(b, n, c).reshape(b * n, c)
            z[flat] = self.encoder(x.reshape(b * n, c, t)[flat], ok[flat]).to(z.dtype)
        h = torch.cat((self.cls.expand(b, -1, -1), z.reshape(b, n, -1).to(self.cls.dtype)), dim=1)
        valid = torch.cat((torch.ones(b, 1, dtype=torch.bool, device=x.device), instance_ok), dim=1)
        tt = torch.cat((time.new_zeros(b, 1), time), dim=1)                           # the classification token sits at the probe (0 s)
        for relation in self.relations:
            h = relation(h, valid, tt)
        return self.classifier(h[:, 0]).squeeze(-1)


# -------------------------------------------------------------------------------------------------- EEGNet
class EEGNetEncoder(nn.Module):
    """EEGNet-8,2 (Lawhern et al. 2018; reference implementation arl-eegmodels, EEGNet()) up to the flatten layer.

    Temporal kernel = half the sampling rate (64 samples at 128 Hz); separable kernel 16 samples after the first
    pooling (0.5 s).  Keras BatchNormalization defaults (momentum 0.99, epsilon 1e-3) are reproduced.  The
    max-norm constraint of the depthwise spatial filter (1.0) is applied by `apply_max_norm` after every step.
    """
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

    def forward(self, x):                                                             # (instances, channels, samples)
        return self.block2(self.block1(x[:, None])).flatten(1)


class EEGNetBag(nn.Module):
    def __init__(self, channels=128, samples=256, pooling='mean', dropout=0.25, attention_dim=64):
        super().__init__()
        assert pooling in ('mean', 'gated')
        self.encoder, self.pooling = EEGNetEncoder(channels, samples, dropout=dropout), pooling
        d = self.encoder.out_dim
        if pooling == 'gated':                                                        # Ilse et al. 2018, gated attention
            self.att_v, self.att_u, self.att_w = nn.Linear(d, attention_dim), nn.Linear(d, attention_dim), nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(d, 1)

    def forward(self, x, instance_ok, channel_ok, time):
        b, n, c, t = x.shape
        x = x * channel_ok[:, None, :, None]                                          # flagged channels carry zeros
        z = x.new_zeros(b * n, self.encoder.out_dim)
        flat = instance_ok.reshape(-1)
        z[flat] = self.encoder(x.reshape(b * n, c, t)[flat]).to(z.dtype)
        z = z.reshape(b, n, -1)
        if self.pooling == 'mean':
            w = instance_ok.to(z.dtype)
            w = w / w.sum(dim=1, keepdim=True)
        else:
            a = self.att_w(torch.tanh(self.att_v(z)) * torch.sigmoid(self.att_u(z))).squeeze(-1)
            w = a.masked_fill(~instance_ok, -torch.inf).softmax(dim=1)
        return self.classifier((w[:, :, None] * z).sum(dim=1)).squeeze(-1)

    @torch.no_grad()
    def apply_max_norm(self):
        """Keras max_norm constraints of the reference implementation: depthwise filters 1.0, classifier 0.25."""
        for weight, limit in ((self.encoder.block1[2].weight, 1.0), (self.classifier.weight, 0.25)):
            norm = weight.flatten(1).norm(dim=1).clamp_min(1e-12)                     # one norm per output filter / unit
            weight.mul_((norm.clamp(max=limit) / norm).reshape(-1, *([1] * (weight.dim() - 1))))


def build(condition, channels=128, samples=256):
    if condition.startswith('patchmil'):
        return PatchMIL(channels=channels, phase={'patchmil_full': 'full', 'patchmil_nophase': 'none', 'patchmil_shared': 'shared'}[condition])
    return EEGNetBag(channels=channels, samples=samples, pooling={'eegnet_mean': 'mean', 'eegnet_gated': 'gated'}[condition])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
