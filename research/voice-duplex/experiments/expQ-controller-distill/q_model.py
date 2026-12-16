"""Two-channel causal models. Only the mel tail, own envelopes and recurrent/KV state cross calls."""
import sys

import torch
from torch import nn
from torch.nn import functional as F

from q_paths import RIGHTNOW

sys.path.insert(0, str(RIGHTNOW))
from controller.encoder.student import StreamingMel
from duplex.streaming import CausalTransformer

ARMS = {
    "gru64": (32, 64),
    "gru64-no-lag": (32, 64),
    "gru64-hard": (32, 64),
    "gru128": (64, 128),
    "gru256": (128, 256),
    "transformer128": (32, 128),
    # Q2 (README): smaller causal transformers, 4 layers, 4 heads, 64 decision frames of history.
    "transformer96": (32, 96),
    "transformer64": (32, 64),
    "transformer64-l2": (32, 64),
}
LAYERS = {"transformer64-l2": 2}


def correlations(mels, previous=None):
    batch, _, hops, _ = mels.shape
    frames = hops // 8
    coarse = mels.float().reshape(batch, 2, hops, 16, 8).mean(-1)
    if previous is None:
        previous = coarse.new_zeros(batch, 16, 16)
    own = torch.cat((previous, coarse[:, 1]), dim=1)
    windows = own.unfold(1, 8, 1).unfold(1, 17, 8).permute(0, 1, 4, 3, 2)
    mic = coarse[:, 0].reshape(batch, frames, 1, 8, 16)

    def normalize(x):
        return F.normalize((x - x.mean(dim=-2, keepdim=True)).flatten(-2), dim=-1, eps=1e-6)

    return (normalize(windows) * normalize(mic)).sum(-1), own[:, -16:].contiguous()


class Student(nn.Module):
    def __init__(self, arm, fb=None):
        super().__init__()
        self.arm = arm
        proj, width = ARMS[arm]
        self.mel = StreamingMel(fb)
        self.proj = nn.Linear(128, proj)
        self.mix = nn.Linear(16 * proj + 17, width)
        self.transformer = arm.startswith("transformer")
        self.temporal = (CausalTransformer(width, LAYERS.get(arm, 4), 4, 64) if self.transformer else
                         nn.GRU(width, width, 2, batch_first=True))
        self.head = nn.Linear(width, 4)

    def tokens(self, mels, corr):
        batch, _, hops, _ = mels.shape
        projected = self.proj(mels.float()).relu().reshape(batch, 2, hops // 8, -1)
        if self.arm == "gru64-no-lag":
            corr = torch.zeros_like(corr)
        return self.mix(torch.cat((projected[:, 0], projected[:, 1], corr), -1)).relu()

    def forward(self, mels, corr):
        x = self.tokens(mels, corr)
        y = self.temporal(x) if self.transformer else self.temporal(x)[0]
        return self.head(y)

    def step(self, wav, state=None):
        batch = wav.size(0)
        tail, previous, temporal = state if state is not None else (None, None, None)
        mels, tail = self.mel(wav.flatten(0, 1), tail)
        mels = mels.reshape(batch, 2, -1, 128)
        corr, previous = correlations(mels, previous)
        x = self.tokens(mels, corr)
        if self.transformer:
            if temporal is None:
                temporal = self.temporal.init_state()
            y, temporal = self.temporal.step(x, temporal)
        else:
            y, temporal = self.temporal(x, temporal)
        return self.head(y), (tail, previous, temporal)


class CausalDWConvBlock(nn.Module):
    """Streaming-exact causal depthwise-separable conv block (kernel_size=5, residual + LayerNorm)."""

    def __init__(self, dim: int, kernel_size: int = 5):
        super().__init__()
        self.dim = dim
        self.k = kernel_size
        self.norm = nn.LayerNorm(dim)
        self.pw_in = nn.Linear(dim, dim * 2)
        self.dw = nn.Conv1d(dim, dim, kernel_size, groups=dim)
        self.pw_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.pw_in(h).chunk(2, dim=-1)
        h = (u * torch.sigmoid(v)).transpose(1, 2)
        h = F.pad(h, (self.k - 1, 0))
        return x + self.pw_out(F.silu(self.dw(h).transpose(1, 2)))

    def step(self, x: torch.Tensor, cache: torch.Tensor | None):
        h = self.norm(x)
        u, v = self.pw_in(h).chunk(2, dim=-1)
        h = (u * torch.sigmoid(v)).transpose(1, 2)
        if cache is None:
            cache = h.new_zeros(h.size(0), self.dim, self.k - 1)
        h_cat = torch.cat([cache, h], dim=-1)
        new_cache = h_cat[:, :, -(self.k - 1) :].contiguous()
        y = self.dw(h_cat).transpose(1, 2)
        return x + self.pw_out(F.silu(y)), new_cache


class Q4Student(nn.Module):
    """Multi-architecture two-channel causal duplex student with exact streaming parity."""

    SPECS = {
        "conformer64-l2": (32, 64),
        "gru64-attn": (32, 64),
        "transformer96-l3": (32, 96),
    }

    def __init__(self, arm: str, fb=None):
        super().__init__()
        self.arm = arm
        proj, width = self.SPECS[arm]
        self.mel = StreamingMel(fb)
        self.proj = nn.Linear(128, proj)
        self.mix = nn.Linear(16 * proj + 17, width)
        self.conv = CausalDWConvBlock(width, kernel_size=5) if arm == "conformer64-l2" else None
        self.gru = nn.GRU(width, width, 1, batch_first=True) if arm == "gru64-attn" else None
        self.gru_norm = nn.LayerNorm(width) if arm == "gru64-attn" else None
        n_layers = 3 if arm == "transformer96-l3" else 2
        self.temporal = CausalTransformer(width, n_layers, 4, 64)
        self.head = nn.Linear(width, 4)

    def tokens(self, mels: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        batch, _, hops, _ = mels.shape
        projected = self.proj(mels.float()).relu().reshape(batch, 2, hops // 8, -1)
        return self.mix(torch.cat((projected[:, 0], projected[:, 1], corr), -1)).relu()

    def forward(self, mels: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        x = self.tokens(mels, corr)
        if self.conv is not None:
            x = self.conv(x)
        if self.gru is not None:
            g, _ = self.gru(x)
            x = self.gru_norm(x + g)
        return self.head(self.temporal(x))

    def step(self, wav: torch.Tensor, state=None):
        batch = wav.size(0)
        tail, previous, pre_state, temporal = state if state is not None else (None, None, None, None)
        mels, tail = self.mel(wav.flatten(0, 1), tail)
        mels = mels.reshape(batch, 2, -1, 128)
        corr, previous = correlations(mels, previous)
        x = self.tokens(mels, corr)
        if self.conv is not None:
            x, pre_state = self.conv.step(x, pre_state)
        if self.gru is not None:
            g, pre_state = self.gru(x, pre_state)
            x = self.gru_norm(x + g)
        if temporal is None:
            temporal = self.temporal.init_state()
        y, temporal = self.temporal.step(x, temporal)
        return self.head(y), (tail, previous, pre_state, temporal)


def load_export(path):
    export = torch.load(path, map_location="cpu", weights_only=True)
    arm = export["arm"]
    model = Student(arm) if arm in ARMS else Q4Student(arm)
    model.load_state_dict(export["model"])
    return model.eval()
