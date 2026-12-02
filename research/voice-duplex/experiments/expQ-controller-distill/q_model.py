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


def load_export(path):
    export = torch.load(path, map_location="cpu", weights_only=True)
    model = Student(export["arm"])
    model.load_state_dict(export["model"])
    return model.eval()
