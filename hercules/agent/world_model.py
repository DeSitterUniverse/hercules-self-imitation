"""Compact action-conditioned world model with batched latent search.

All plans are evaluated in the learned model. No simulator, trajectory, level
identifier or game readout is available to the planner.
"""

import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .temporal import HISTORY

FORMAT = "vision-plan-v1"
KEYS = ("move", "jump", "button", "fly", "slam", "charge", "attack", "strike", "rise", "pulse")
LATENT = 384
WIDTH = 6
DEPTH = 3


def rgb(image):
    return cv2.resize(image, (96, 72), interpolation=cv2.INTER_AREA)


def describe(move):
    """Share features across actions with the same buttons or similar duration."""
    key = [float(move.key == name) for name in KEYS]
    mask = [float(bool(move.direction & (1 << i))) for i in range(11)]
    timing = [math.log1p(t) / 8 for t in (move.hold, move.lead, move.frames)]
    return key + mask + timing


def discount(frames):
    # A 12-frame tap and a 96-frame jump cover different amounts of game time.
    return 0.997 ** (frames / 60.0)


def siblings(actions):
    """Nearest distinct duration with the same action family and button mask."""
    result = []
    for i, a in enumerate(actions):
        matches = [
            j
            for j, b in enumerate(actions)
            if b.key == a.key
            and b.direction == a.direction
            and b.frames != a.frames
            and b.frames <= 256
        ]
        result.append(min(matches, key=lambda j: abs(actions[j].frames - a.frames), default=i))
    return torch.tensor(result)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1)
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class WorldModel(nn.Module):
    """A visual representation, recurrent dynamics and shared prediction heads."""

    def __init__(self, actions):
        super().__init__()
        n = len(actions)
        self.register_buffer(
            "codes", torch.tensor([describe(m) for m in actions]), persistent=False
        )
        self.register_buffer(
            "discounts", torch.tensor([discount(m.frames) for m in actions]), persistent=False
        )
        self.register_buffer("sibling", siblings(actions), persistent=False)
        self.action = nn.Sequential(nn.Linear(self.codes.size(1), 96), nn.SiLU(), nn.Linear(96, 96))
        self.spatial = nn.Sequential(
            nn.PixelUnshuffle(4),
            nn.Conv2d(48, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, 3, 1),
            nn.SiLU(),
            Residual(),
            nn.Flatten(),
            nn.Linear(64 * 6 * 8, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.recent = nn.Sequential(
            nn.Flatten(), nn.Linear((HISTORY + 1) * 128, 384), nn.LayerNorm(384), nn.SiLU()
        )
        self.fuse = nn.Sequential(nn.Linear(256 + 384 + 96, LATENT), nn.LayerNorm(LATENT))
        self.cell = nn.GRUCell(96, LATENT)
        self.residual = nn.Sequential(nn.Linear(LATENT, 768), nn.SiLU(), nn.Linear(768, LATENT))
        self.norm = nn.LayerNorm(LATENT)
        self.policy = nn.Sequential(nn.Linear(LATENT, 512), nn.SiLU(), nn.Linear(512, n))
        self.value = nn.Sequential(nn.Linear(LATENT, 192), nn.SiLU(), nn.Linear(192, 1), nn.Tanh())
        self.reward = nn.Sequential(
            nn.Linear(LATENT + 96, 192), nn.SiLU(), nn.Linear(192, 1), nn.Tanh()
        )
        self.project = nn.Sequential(nn.Linear(LATENT, 256), nn.SiLU(), nn.Linear(256, 128))

    def represent(self, images, context, previous):
        pixels = images.permute(0, 3, 1, 2).float() / 128 - 1
        prior = self.action(self.codes[previous.clamp_min(0)]) * (previous[:, None] >= 0)
        return self.fuse(torch.cat([self.spatial(pixels), self.recent(context), prior], dim=-1))

    def transition(self, state, labels):
        action = self.action(self.codes[labels])
        reward = self.reward(torch.cat([state, action], dim=-1)).squeeze(-1)
        hidden = self.cell(action, state)
        return self.norm(hidden + self.residual(hidden)), reward

    def predict(self, state):
        return self.policy(state), self.value(state).squeeze(-1)

    def candidates(self, prior):
        # Reserve one slot for a timing variant, without repeating a candidate.
        top = prior.topk(WIDTH, dim=-1).indices
        other = self.sibling[top[:, 0]]
        replace = ~(top == other[:, None]).any(dim=-1)
        last = torch.where(replace, other, top[:, -1])
        return torch.cat((top[:, :-1], last[:, None]), dim=1)

    def imagine(self, state, prior):
        """Expand six root moves. Halve the frontier after each imagined step.

        Each survivor keeps its root identity. Bootstrap with the predicted
        value, then refine by rolling the learned policy forward. The values
        returned for each action average all available depths for that action.
        """
        batch = state.size(0)
        actions = self.candidates(prior)
        root = actions
        policy = self.policy(state).log_softmax(-1).gather(1, root)
        scores = prior.gather(1, root)
        slots = torch.arange(WIDTH, device=state.device)
        active = slots.expand(batch, -1)
        hidden = state[:, None].expand(-1, WIDTH, -1)
        rewards = torch.zeros_like(scores)
        weights = torch.ones_like(scores)
        sums = torch.zeros_like(scores)
        counts = torch.zeros_like(scores)
        for depth in range(DEPTH):
            width = actions.size(1)
            nxt, r = self.transition(hidden.flatten(0, 1), actions.flatten())
            logits, v = self.predict(nxt)
            rewards = rewards + weights * r.view(batch, width)
            weights = weights * self.discounts[actions]
            q = rewards + weights * v.view(batch, width)
            # Each survivor belongs to one original slot. A six-column mask
            # keeps this reduction on DirectML, which lacks scatter-add.
            membership = (active[:, :, None] == slots).to(q.dtype)
            sums = sums + (membership * q[:, :, None]).sum(1)
            counts = counts + membership.sum(1)
            if depth + 1 == DEPTH:
                break
            merit = (scores + 0.25 * policy).gather(1, active) + 4 * q
            keep = merit.topk((width + 1) // 2, dim=1).indices
            active = active.gather(1, keep)
            hidden = nxt.view(batch, width, -1).gather(1, keep[:, :, None].expand(-1, -1, LATENT))
            actions = logits.argmax(-1).view(batch, width).gather(1, keep)
            rewards = rewards.gather(1, keep)
            weights = weights.gather(1, keep)
        return root, scores, policy, sums / counts


def select(plan, policy_weight, value_weight):
    root, prior, policy, values = plan
    utility = prior + policy_weight * policy + value_weight * values
    return root.gather(1, utility.argmax(1, keepdim=True)).flatten()


def plan(model, state, scores, weights, *, lookahead=True):
    """Shared tensor operations for PyTorch inference and DirectML export."""
    if not lookahead:
        root = model.candidates(scores)
        utility = scores.gather(1, root) + weights[0] * model.policy(state).gather(1, root)
        return root.gather(1, utility.argmax(1, keepdim=True)).flatten(), root
    imagined = model.imagine(state, scores)
    return select(imagined, *weights), imagined[0]


def decide(model, image, context, previous, scores, weights, *, lookahead=True):
    current = torch.from_numpy(np.ascontiguousarray(rgb(image)))[None]
    state = model.represent(current, context, torch.tensor([previous]))
    decision, _ = plan(model, state, scores, weights, lookahead=lookahead)
    return decision.item()
