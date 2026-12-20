"""Offline sensitivity test on fixed observations. This does not count game wins."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .dataset import file_hash
from .policy import Controller, History


@torch.inference_mode()
def probe(checkpoint, dataset, output, seed=83):
    """Ablate recent visual inputs one decision at a time without changing the rollouts."""
    policy = Controller(checkpoint)
    if policy.head is not None:
        raise ValueError("This three-frame ablation only supports the original CNN")
    vocabulary = {(m.key, m.direction, m.hold, m.lead): i for i, m in enumerate(policy.actions)}
    with np.load(dataset, allow_pickle=False) as data:
        images = data["images"]
        targets = torch.tensor([vocabulary[tuple(a)] for a in json.loads(str(data["actions"]))])
    history = History()
    obs = torch.from_numpy(np.stack([history.state(image) for image in images]))
    rng = torch.Generator().manual_seed(seed)

    def correct(x):
        scores = torch.cat([policy.network(batch)[1] for batch in x.split(64)])
        return int((scores.argmax(1) == targets).sum())

    def noise(bound):
        jitter = torch.randint(-bound, bound + 1, obs.shape, dtype=torch.int16, generator=rng)
        return (obs + jitter).clamp_(0, 255).byte()

    without_current = obs.clone()
    without_current[:, 0] = 0
    result = dict(
        checkpoint=file_hash(Path(checkpoint)),
        dataset=file_hash(Path(dataset)),
        seed=seed,
        decisions=len(obs),
        correct=dict(
            clean=correct(obs),
            uniform_noise_8=correct(noise(8)),
            uniform_noise_32=correct(noise(32)),
            no_history=correct(obs[:, [0, 0, 0]]),
            missing_current=correct(without_current),
            blank=correct(torch.zeros_like(obs)),
        ),
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("dataset")
    parser.add_argument("output")
    args = parser.parse_args()
    probe(args.model, args.dataset, args.output)
