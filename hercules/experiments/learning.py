"""Train a recurrent prediction of the next move using earlier visual features."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..agent.dataset import file_hash
from ..agent.moves import Move
from ..agent.policy import Controller, History
from ..agent.temporal import TemporalHead, windows


@dataclass
class Examples:
    context: torch.Tensor
    labels: torch.Tensor


class Reference:
    def __init__(self, source, checkpoint):
        source = Path(source)
        self.folder = source.parent
        self.checkpoint = Path(checkpoint)
        self.fingerprint = file_hash(self.checkpoint)
        model = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if model["format"] != "vision-v1":
            raise ValueError("Use an exported vision-v1 CNN as the reference")
        self.controller = Controller(checkpoint)
        if self.controller.head is not None or self.controller.margin:
            raise ValueError("Use the original single-path CNN as the reference")
        self.index = {move: i for i, move in enumerate(self.controller.actions)}
        self.network = self.controller.network.requires_grad_(False)
        with np.load(source, allow_pickle=False) as f:
            self.images = f["images"]
            if "metadata" in f:
                self.meta = json.loads(str(f["metadata"]))
                if self.meta["model"] != self.fingerprint:
                    raise ValueError("Reference belongs to a different model")
                moves = [Move(**row["move"]) for row in self.meta["rows"]]
            else:
                self.meta = None
                moves = [Move(*move) for move in json.loads(str(f["actions"]))]
        self.labels = torch.tensor([self.index[m] for m in moves])
        history = History()
        self.pixels = torch.from_numpy(np.stack([history.state(im) for im in self.images]))
        features = torch.cat([self.network(x)[0] for x in self.pixels.split(64)])
        self.scores = self.network.classify(features)
        if not torch.equal(self.scores.argmax(1), self.labels):
            raise ValueError("Reference does not match the frozen CNN")
        self.clean = Examples(windows(features), self.labels)


@torch.no_grad()
def compatible_scale(reference, head):
    """One global weight that preserves every original clean argmax."""
    correction = torch.cat([head(x[:, :-1]) for x in reference.clean.context.split(128)])
    true = reference.labels[:, None]
    base = reference.scores
    margin = base.gather(1, true) - base
    adverse = correction - correction.gather(1, true)
    smaller = adverse > 0
    if not smaller.any():
        return 1.0
    bound = float((margin[smaller] / adverse[smaller]).min())
    return min(1.0, 0.95 * bound)


def save(reference, head, path, **description):
    if file_hash(reference.checkpoint) != reference.fingerprint:
        raise ValueError("Reference changed during training")
    checkpoint = torch.load(reference.checkpoint, map_location="cpu", weights_only=True)
    scale = compatible_scale(reference, head)
    out = Path(path)
    out.parent.mkdir(exist_ok=True, parents=True)
    checkpoint.update(
        format="vision-gru-v1",
        temporal=head.state_dict(),
        scale=scale,
        parent=reference.fingerprint,
        experiment=description,
    )
    torch.save(checkpoint, out)
    print("Saved", out, file_hash(out), "recurrent scale", scale, flush=True)
    return scale


def correction_examples(reference, path):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if reference.meta is None or (data["trace"], data["reference_seed"]) != (
        reference.meta["trace"],
        reference.meta["seed"],
    ):
        raise ValueError("Correction source does not match the training split")
    train_sites = {a["step"] for a in reference.meta["anchors"] if a["split"] == "train"}
    if not set(data["steps"]) <= train_sites:
        raise ValueError("Recovery data contains a held-out disturbance site")
    if not len(data["steps"]) == len(data["labels"]) == len(data["context"]):
        raise ValueError("Missing provenance for recovery examples")
    return Examples(data["context"], data["labels"])


def fit(reference, output, *, corrections=None, epochs=40, seed=154, threads=3):
    """Predict the next move from history, retaining the existing image classifier."""
    if epochs < 1 or threads < 1:
        raise ValueError("Use positive epochs and threads")
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    head = TemporalHead(len(reference.index))
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    x, y = reference.clean.context, reference.labels
    n = len(y)
    extra = 0
    if corrections:
        data = correction_examples(reference, corrections)
        x = torch.cat((x, data.context))
        y = torch.cat((y, data.labels))
        extra = len(y) - n
    base = reference.network.classify(x[:, -1])
    for epoch in range(epochs):
        head.train()
        order = torch.arange(n)
        if extra:
            order = torch.cat((order, n + torch.randint(extra, (n // 2,))))
        for ids in order[torch.randperm(len(order))].split(96):
            delta = head(x[ids, :-1])
            # The auxiliary task prevents the strong frozen classifier from
            # starving the recurrent weights of gradients on familiar views.
            loss = F.cross_entropy(base[ids] + delta, y[ids]) + F.cross_entropy(delta, y[ids])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1)
            opt.step()
        sched.step()
        if (epoch + 1) % 10 == 0:
            print("GRU epoch", epoch + 1, "of", epochs, flush=True)
    head.eval()
    return save(
        reference,
        head,
        output,
        method="imitation",
        correction_examples=extra,
        corrections=file_hash(Path(corrections)) if corrections else None,
        epochs=epochs,
        seed=seed,
    )
