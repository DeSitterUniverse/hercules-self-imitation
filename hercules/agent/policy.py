"""Visual action selection for the CNN, recurrent and latent planning policies.

Training data come exclusively from the agent's own verified explorations.
No trajectory lookup, progress readout, level identifiers or absolute time.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .dataset import file_hash
from .moves import Move
from .temporal import TemporalHead, advance
from .world_model import FORMAT as PLAN_FORMAT
from .world_model import WorldModel, decide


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
        self.recent = (-1, -1, -1)
        self.run = 0

    def state(self, image):
        x = frame(image)
        self.images = (self.images + [x])[-3:]
        return np.stack([self.images[max(0, len(self.images) - i)] for i in (1, 2, 3)])

    def update(self, label):
        self.run = self.run + 1 if label == self.recent[0] else 1
        self.recent = (label, *self.recent[:2])


def alternatives(pixels, targets, size):
    """Give all successful choices at indistinguishable visual inputs equal credit."""
    labels = nn.functional.one_hot(targets, size).float()
    groups = {}
    for i, x in enumerate(pixels.numpy()):
        groups.setdefault(x.tobytes(), []).append(i)
    for indices in groups.values():
        if len(indices) > 1:
            choices = labels[indices].amax(0)
            labels[indices] = choices / choices.sum()
    return labels


def separation(logits, valid):
    """Learn one global logit margin separating supported and unsupported actions."""
    gaps = logits.amax(1, keepdim=True) - logits
    inside = gaps[valid].max().item()
    if valid.all() or not (valid.sum(1) > 1).any():
        return 0.0
    outside = gaps[~valid].min().item()
    if inside >= outside:
        return 0.0
    return (inside + outside) / 2


def train(datasets, checkpoint, epochs=20, threads=4, seed=28):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    records = {}
    vocabulary = {}
    sources = []
    horizon = 0
    for f in map(Path, datasets):
        with np.load(f, allow_pickle=False) as data:
            moves = json.loads(str(data["actions"]))
            horizon = max(horizon, len(moves))
            hist = History()
            for image, action in zip(data["images"], moves, strict=True):
                label = vocabulary.setdefault(tuple(action), len(vocabulary))
                x = hist.state(image)
                records[x.tobytes(), hist.recent, hist.run, label] = (
                    x,
                    hist.recent,
                    hist.run,
                    label,
                )
                hist.update(label)
        sources.append(dict(file=str(f), sha256=file_hash(f)))
    if not records:
        raise ValueError("No verified data")
    items = list(records.values())
    rng.shuffle(items)
    pixels, contexts, runs, targets = [
        torch.from_numpy(np.stack(v)) for v in zip(*items, strict=True)
    ]
    network = Vision(len(vocabulary)).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(network.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    weights = targets.bincount().float().pow(-0.35)
    soft = alternatives(pixels, targets, len(vocabulary)) if len(sources) > 1 else None
    if soft is not None:
        print("multi-action examples", int(((soft > 0).sum(1) > 1).sum()), flush=True)
        scale = soft @ weights
    for epoch in range(epochs):
        correct = 0
        for idx in torch.randperm(len(targets)).split(64):
            opt.zero_grad(set_to_none=True)
            z, scores = network(pixels[idx])
            if soft is None:
                loss = nn.functional.cross_entropy(scores, targets[idx], weight=weights)
            else:
                losses = nn.functional.cross_entropy(scores, soft[idx], reduction="none")
                loss = (losses * scale[idx]).sum() / scale[idx].sum()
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
        margin = 0.0
        if soft is not None:
            valid = soft > 0
            margin = separation(logits, valid)
            mistakes = int((~valid.gather(1, logits.argmax(1, keepdim=True))).sum())
            print("unsupported predictions", mistakes, "sampling margin", margin, flush=True)
        thumbnails = nn.functional.avg_pool2d(pixels.float(), 2).flatten(1).round().byte()
    output = Path(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            format="exploration-v1",
            vocab=list(vocabulary),
            sources=sources,
            seed=seed,
            epochs=epochs,
            errors=misses,
            examples=len(items),
            horizon=horizon,
            margin=margin,
            weights=network.state_dict(),
            visual=learned,
            pixels=thumbnails,
            labels=targets,
            recent=contexts,
            runs=runs,
        ),
        output,
    )
    print(
        "fitted", len(items), "examples,", len(vocabulary), "actions", file_hash(output), flush=True
    )


def export(source, output):
    """Deploy network weights and pad vocabulary without any training examples."""
    model = torch.load(source, weights_only=True, map_location="cpu")
    if model["format"] != "exploration-v1":
        raise ValueError("Expected an exploration checkpoint")
    info = {
        k: v for k, v in model.items() if k not in {"pixels", "visual", "labels", "recent", "runs"}
    }
    info["format"] = "vision-v1"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(info, output)
    print("network", file_hash(output), flush=True)


class Controller:
    def __init__(
        self, checkpoint, neural_only=True, *, sample_seed=None, lookahead=True, gpu=False
    ):
        torch.set_num_threads(1)
        model = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if model["format"] not in ("exploration-v1", "vision-v1", "vision-gru-v1", PLAN_FORMAT):
            raise ValueError("Unknown model")
        self.actions = [Move(*v) for v in model["vocab"]]
        self.network = Vision(len(self.actions))
        self.network.load_state_dict(model["weights"])
        self.network.eval()
        self.head = None
        self.history = None
        self.planner = None
        self.overrides = 0
        self.lookahead = lookahead
        if not lookahead and model["format"] != PLAN_FORMAT:
            raise ValueError("Search ablation requires a planning checkpoint")
        if model["format"] in ("vision-gru-v1", PLAN_FORMAT):
            self.head = TemporalHead(len(self.actions))
            self.head.load_state_dict(model["temporal"])
            self.head.eval()
            self.scale = model["scale"]
        if model["format"] == PLAN_FORMAT:
            self.planner = WorldModel(self.actions)
            self.planner.load_state_dict(model["world_model"])
            self.planner.eval()
            self.weights = model["planning_weights"]
        self.neural_only = neural_only
        self.backend = None
        self.session = None
        if gpu:
            if not neural_only or model["format"] == "exploration-v1":
                raise ValueError("DirectML requires an exported visual policy")
            from .gpu import shared_session

            self.fingerprint = file_hash(Path(checkpoint))
            self.session = shared_session(self)
            self.backend = self.session.info
        self.margin = model.get("margin", 0.0)
        if sample_seed is not None and (not neural_only or not self.margin):
            raise ValueError("Sampling needs a neural model trained on separated alternatives")
        self.sampler = random.Random(sample_seed) if sample_seed is not None else None
        self.hist = History()
        if neural_only:
            return
        if model["format"] != "exploration-v1":
            raise ValueError("No action memory in this model")
        self.keys = torch.cat(
            [model["pixels"].float() / np.sqrt(model["pixels"].shape[1]), model["visual"] * 1.8],
            dim=1,
        ).float()
        self.norm = self.keys.square().sum(1)
        self.labels = model["labels"]
        self.recent = model["recent"]
        self.runs = model["runs"]
        self.context_weight = torch.tensor([700.0, 260.0, 120.0])

    @torch.inference_mode()
    def observe(self, image):
        """Advance only the visual history, without inventing a previous action."""
        stack = self.hist.state(image)[None]
        x = torch.from_numpy(stack)
        if self.session is not None:
            if self.lookahead != self.session.lookahead:
                from .gpu import shared_session

                self.session = shared_session(self)
            z, scores, self.planned, self.candidates = self.session.predict(
                stack, self.history, image, self.hist.recent[0]
            )
            if self.head is not None:
                self.history = advance(self.history, z)
            return x, z, scores
        z, scores = self.network(x)
        if self.head is not None:
            self.history = advance(self.history, z)
            scores = scores + self.scale * self.head(self.history[:, :-1])
        return x, z, scores

    @torch.inference_mode()
    def choose(self, image):
        x, z, scores = self.observe(image)
        if self.planner is not None:
            label = (
                self.planned
                if self.session is not None
                else decide(
                    self.planner,
                    image,
                    self.history,
                    self.hist.recent[0],
                    scores,
                    self.weights,
                    lookahead=self.lookahead,
                )
            )
            self.overrides += int(label != scores.argmax(1).item())
        elif self.sampler is not None:
            options = (scores[0] >= scores.max() - self.margin).nonzero().flatten().tolist()
            label = self.sampler.choice(options) if len(options) > 1 else options[0]
        elif self.neural_only:
            label = scores.argmax(1).item()
        else:
            pix = nn.functional.avg_pool2d(x.float(), 2).flatten().round()
            key = torch.cat([pix / np.sqrt(pix.numel()), z.flatten() * 1.8]).float()
            dist = self.norm - 2 * torch.mv(self.keys, key)
            context = torch.tensor(self.hist.recent)
            dist += ((context != self.recent) * self.context_weight).sum(1)
            dist += 85 * (self.runs - self.hist.run).abs().clamp_max(10)
            label = self.labels[dist.argmin()].item()
        self.hist.update(label)
        return self.actions[label]
