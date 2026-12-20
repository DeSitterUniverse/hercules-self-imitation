"""A bounded visual memory for a frozen campaign classifier."""

import torch
from torch import nn

# The newest vector already includes the current and two previous pictures.
# Six older vectors provide a history of nine distinct decision boundaries.
HISTORY = 6


class TemporalHead(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.rnn = nn.GRU(128, 160, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, size))

    def forward(self, previous):
        _, h = self.rnn(previous)
        return self.output(h[-1])


def windows(features):
    """Causal windows with the same left padding as streaming inference."""
    padded = torch.cat((features[:1].expand(HISTORY, -1), features))
    return padded.unfold(0, HISTORY + 1, 1).transpose(1, 2).contiguous()


def advance(previous, current):
    if previous is None:
        return current[:, None, :].expand(-1, HISTORY + 1, -1).contiguous()
    return torch.cat((previous[:, 1:], current[:, None, :]), dim=1)
