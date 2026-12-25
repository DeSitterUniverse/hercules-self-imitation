"""On-policy PPO updates on local, finite-horizon recovery episodes."""

import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from ..agent.dataset import file_hash
from ..agent.policy import Controller
from ..agent.temporal import HISTORY
from .learning import correction_examples, save
from .trials import Workers, aggregate, cases, logits, rollout


def advantages(rewards, values, ends, gamma=0.97, lam=0.95):
    """Generalized advantage estimation with a zero bootstrap at every episode end."""
    out = torch.empty_like(rewards)
    carry = following = 0.0
    for i in reversed(range(len(rewards))):
        if ends[i]:
            carry = following = 0.0
        delta = rewards[i] + gamma * following - values[i]
        out[i] = carry = delta + gamma * lam * carry
        following = values[i]
    return out


def clipped(logp, old, advantage):
    ratio = (logp - old).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()


def samples(episodes):
    active = [e for e in episodes if e.labels]
    if not active:
        raise ValueError("No actions survived the injected inputs")
    x = torch.stack([v for e in active for v in e.contexts])
    actions = torch.tensor([a for e in active for a in e.labels])
    old = torch.tensor([p for e in active for p in e.old_logp])
    rewards = torch.tensor([v for e in active for v in e.rewards])
    ends = [i == len(e.labels) - 1 for e in active for i in range(len(e.labels))]
    return x, actions, old, rewards, ends


def tune(ref, model, output, workers, *, updates=8, batch=20, seed=165, corrections=None):
    if min(updates, batch) < 1:
        raise ValueError("Expected positive PPO batch and update counts")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    c = Controller(model)
    extra = correction_examples(ref, corrections) if corrections else None
    if (
        c.head is None
        or c.planner is not None
        or torch.load(model, map_location="cpu", weights_only=True)["parent"] != ref.fingerprint
    ):
        raise ValueError("PPO needs a recurrent child of the reference CNN")
    value = nn.Sequential(
        nn.Flatten(), nn.Linear(128 * (HISTORY + 1), 128), nn.Tanh(), nn.Linear(128, 1)
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": c.head.parameters(), "lr": 0.00025},
            {"params": value.parameters(), "lr": 0.001},
        ]
    )
    temperature = 3.0

    def distribution(x):
        return Categorical(logits=logits(ref.network, c.head, c.scale, x) / temperature)

    def run(game, job):
        case, sample_seed = job
        generator = torch.Generator().manual_seed(sample_seed)

        def draw(context):
            dist = distribution(context)
            selected = torch.multinomial(dist.probs, 1, generator=generator).flatten()
            return selected.item(), dist.log_prob(selected).item()

        return rollout(game, ref, case, draw)

    training = list(cases(ref, "train"))
    log = []
    with Workers(workers) as pool:
        for iteration in range(updates):
            c.head.eval()
            jobs = [(rng.choice(training), rng.randrange(2**31)) for _ in range(batch)]
            episodes = pool.run(run, jobs)
            x, actions, old, rewards, ends = samples(episodes)
            with torch.no_grad():
                if not torch.allclose(distribution(x).log_prob(actions), old, atol=2e-5):
                    raise RuntimeError("Rollout log probabilities differ from the behavior policy")
                baseline = value(x).squeeze(-1)
                adv = advantages(rewards, baseline, ends)
                returns = adv + baseline
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
            c.head.train()
            for _ in range(4):
                for idx in torch.randperm(len(x)).split(64):
                    dist = distribution(x[idx])
                    actor = clipped(dist.log_prob(actions[idx]), old[idx], adv[idx])
                    critic = F.smooth_l1_loss(value(x[idx]).squeeze(-1), returns[idx])
                    replay = torch.randint(len(ref.labels), (len(idx),))
                    imitation = F.cross_entropy(
                        distribution(ref.clean.context[replay]).logits, ref.labels[replay]
                    )
                    if extra is not None:
                        # Keep successful off-route responses in the imitation
                        # loss only. They are not samples from the current actor.
                        ids = torch.randint(len(extra.labels), (len(idx),))
                        recovery = F.cross_entropy(
                            distribution(extra.context[ids]).logits, extra.labels[ids]
                        )
                        imitation = 0.5 * (imitation + recovery)
                    loss = actor + 0.5 * critic - 0.003 * dist.entropy().mean() + 0.2 * imitation
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(c.head.parameters(), 0.5)
                    nn.utils.clip_grad_norm_(value.parameters(), 1)
                    optimizer.step()
            entry = dict(iteration=iteration + 1, transitions=len(x), **aggregate(episodes))
            log.append(entry)
            print("PPO", entry, flush=True)
    args = dict(
        method="ppo",
        initial=file_hash(Path(model)),
        seed=seed,
        batch=batch,
        updates=updates,
        temperature=temperature,
    )
    # The critic and simulator feedback are training-only.
    if extra is not None:
        args.update(corrections=file_hash(Path(corrections)), correction_examples=len(extra.labels))
    scale = save(ref, c.head.eval(), output, **args)
    Path(output).with_suffix(".json").write_text(
        json.dumps(
            dict(
                **args,
                trace=ref.meta["trace"],
                reference_seed=ref.meta["seed"],
                scale=scale,
                training=log,
            ),
            indent=2,
        )
        + "\n"
    )
