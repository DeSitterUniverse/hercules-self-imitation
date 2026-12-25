"""Visual action selection for Classic and Adaptive modes.

Training data come exclusively from the agent's own verified explorations.
No trajectory lookup, progress readout, level identifiers or absolute time.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from . import MODES
from .dataset import file_hash
from .moves import Move
from .temporal import TemporalHead, advance


def frame(image):
    return cv2.resize(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (64, 48), interpolation=cv2.INTER_AREA
    )


class Vision(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv2d(3, 24, 5, 2, 2),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 40, 3, 2, 1),
            nn.BatchNorm2d(40),
            nn.SiLU(),
            nn.Conv2d(40, 48, 3, 2, 1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(48 * 6 * 8, 128),
            nn.LayerNorm(128),
        )
        self.classify = nn.Linear(128, size)

    def forward(self, x):
        z = self.embed((x.float() - 78) / 64)
        return z, self.classify(z)


class History:
    def __init__(self):
        self.images = []

    def state(self, image):
        x = frame(image)
        self.images = (self.images + [x])[-3:]
        return np.stack([self.images[max(0, len(self.images) - i)] for i in (1, 2, 3)])


def train(dataset, checkpoint, epochs=60, threads=4, seed=28):
    """Fit the shared CNN from one verified campaign, without exporting examples."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    source = Path(dataset)
    vocabulary = {}
    hist = History()
    with np.load(source, allow_pickle=False) as data:
        moves = json.loads(str(data["actions"]))
        items = [
            (hist.state(image), vocabulary.setdefault(tuple(move), len(vocabulary)))
            for image, move in zip(data["images"], moves, strict=True)
        ]
    if not items:
        raise ValueError("No verified data")
    np.random.default_rng(seed).shuffle(items)
    pixels, targets = [torch.from_numpy(np.stack(v)) for v in zip(*items, strict=True)]
    network = Vision(len(vocabulary)).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(network.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    weights = targets.bincount().float().pow(-0.35)
    for epoch in range(epochs):
        correct = 0
        for idx in torch.randperm(len(targets)).split(64):
            opt.zero_grad(set_to_none=True)
            _, scores = network(pixels[idx])
            loss = nn.functional.cross_entropy(scores, targets[idx], weight=weights)
            loss.backward()
            opt.step()
            correct += int((scores.argmax(1) == targets[idx]).sum())
        sched.step()
        if (epoch + 1) % 5 == 0:
            print(epoch + 1, len(items), correct / len(items), flush=True)
    network.eval()
    with torch.no_grad():
        learned = torch.cat([network(b)[0] for b in pixels.split(128)])
        logits = network.classify(learned)
        misses = int((logits.argmax(1) != targets).sum())
        print("offline classification errors", misses, "of", len(items), flush=True)
    output = Path(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            format="vision-v1",
            vocab=list(vocabulary),
            sources=[dict(file=str(source), sha256=file_hash(source))],
            seed=seed,
            epochs=epochs,
            errors=misses,
            examples=len(items),
            weights=network.state_dict(),
        ),
        output,
    )
    return misses


class Controller:
    """Both modes share the same visual classifier and action vocabulary."""

    def __init__(self, checkpoint, *, mode="classic", gpu=False):
        if mode not in MODES:
            raise ValueError(f"Unknown policy mode {mode}")
        torch.set_num_threads(1)
        model = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if model["format"] not in ("vision-v1", "vision-gru-v1"):
            raise ValueError("Expected an exported visual policy")
        self.mode = mode
        self.horizon = model.get("horizon", model.get("examples"))
        self.actions = [Move(*v) for v in model["vocab"]]
        self.network = Vision(len(self.actions))
        self.network.load_state_dict(model["weights"])
        self.network.eval()
        self.hist = History()
        self.history = None
        self.head = None
        if mode == "adaptive":
            if model["format"] != "vision-gru-v1":
                raise ValueError("Adaptive mode requires a trained GRU")
            self.head = TemporalHead(len(self.actions))
            self.head.load_state_dict(model["temporal"])
            self.head.eval()
            self.scale = model["scale"]
        self.backend = None
        self.session = None
        if gpu:
            from .gpu import shared_session

            self.fingerprint = file_hash(Path(checkpoint))
            self.session = shared_session(self)
            self.backend = self.session.info

    @torch.inference_mode()
    def observe(self, image):
        """Advance visual history without choosing an action at a handoff."""
        stack = self.hist.state(image)[None]
        if self.session is not None:
            z, scores = self.session.predict(stack, self.history)
        else:
            z, scores = self.network(torch.from_numpy(stack))
        if self.head is not None:
            self.history = advance(self.history, z)
            if self.session is None:
                scores = scores + self.scale * self.head(self.history[:, :-1])
        return scores

    def choose(self, image):
        return self.actions[self.observe(image).argmax(1).item()]
