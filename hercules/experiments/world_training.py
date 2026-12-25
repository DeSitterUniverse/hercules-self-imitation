"""Fit recurrent latent dynamics to real branches and distill their outcomes."""

import json
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from ..agent.dataset import file_hash
from ..agent.policy import Controller, frame
from ..agent.temporal import HISTORY, windows
from ..agent.world_model import DEPTH, FORMAT, WorldModel, discount, rgb, select
from .branches import RESERVED, WIDTH, clean_trial, practice, timing_practice
from .trials import logits


@dataclass
class Replay:
    pixels: torch.Tensor
    context: torch.Tensor
    previous: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    returns: torch.Tensor
    success: torch.Tensor
    settled: torch.Tensor
    future: torch.Tensor
    remaining: torch.Tensor


def returns(actions, damage, stop):
    """Value before each action. No bonus for matching the demonstration."""
    rewards = -0.15 * np.clip(np.asarray(damage, dtype=np.float32) / 128, 0, 1)
    if stop in ("clear", "death"):
        rewards[-1] = 1.0 if stop == "clear" else -1.0
    values = np.zeros_like(rewards)
    target = 0.0
    for i in reversed(range(len(actions))):
        target = float(rewards[i]) + discount(actions[i].frames) * target
        values[i] = max(-1.0, target)
    return torch.from_numpy(rewards), torch.from_numpy(values)


@torch.no_grad()
def features(ref, step, images):
    # Reconstruct each causal stack at the injection site. Include the
    # actual image after the last action as a dynamics target only.
    start = step - HISTORY - 1
    prefix = ref.images[start : step + 1]
    if len(prefix) != HISTORY + 2:
        raise ValueError("Not enough visual history")
    gray = torch.from_numpy(np.stack([frame(x) for x in [*prefix, *images]]))
    stacks = gray.unfold(0, 3, 1).permute(0, 3, 1, 2).flip(1)
    learned = torch.cat([ref.network(x)[0] for x in stacks.split(128)])
    return windows(learned)[HISTORY:]


def segment(ref, images, context, labels, previous, damage, stop):
    n = len(labels)
    rewards, values = returns([ref.controller.actions[i] for i in labels], damage, stop)
    return Replay(
        torch.from_numpy(np.stack([rgb(x) for x in images[:n]])),
        context[:n],
        torch.cat([torch.tensor([previous]), labels[:-1]]),
        labels,
        rewards,
        values,
        torch.full((n,), stop == "clear"),
        torch.full((n,), stop in ("clear", "death")),
        context[1 : n + 1, -1],
        torch.arange(n, 0, -1),
    )


def validate(ref, teacher, report, *, timing=False):
    if (
        report["protocol"] != ("partial-outcomes-v1" if timing else "branch-outcomes-v1")
        or report["reference"] != ref.meta["trace"]
        or report["seed"] != ref.meta["seed"]
        or report["prior"] != file_hash(teacher)
        or report["width"] != WIDTH
        or tuple(report["reserved"]) != RESERVED
    ):
        raise ValueError("Mismatched training source")
    positions = timing_practice(ref) if timing else ((case, None) for case in practice(ref))
    expected = [
        (c.step, c.kind, c.stage, c.ticks, rank, remaining)
        for c, remaining in positions
        for rank in range(WIDTH)
    ]
    observed = [
        (r["step"], r["kind"], r["stage"], r["ticks"], r["rank"], r.get("remainder"))
        for r in report["trials"]
    ]
    if observed != expected:
        raise ValueError("Missing, duplicated or held-out training branch")


def dataset(ref, sources):
    pieces = []
    rows = ref.meta["rows"]
    start = 0
    # Results mode can start on a black transition. Only use the headings
    # independently verified by the clean campaign auditor.
    audit = clean_trial(ref)
    for screen in audit["clear_screens"]:
        end = screen["step"] + 1
        if rows[end - 1]["t"] != screen["frame"]:
            raise ValueError("Campaign clear timing changed")
        hp = [r["hp"] for r in rows[start:end]]
        damage = [max(0, x - y) for x, y in zip([hp[0], *hp[:-1]], hp, strict=True)]
        pieces.append(
            segment(
                ref,
                ref.images[start:end],
                ref.clean.context[start : end + 1],
                ref.labels[start:end],
                int(ref.labels[start - 1]) if start else -1,
                damage,
                "clear",
            )
        )
        start = end
    if len(pieces) != 10:
        raise ValueError("Expected ten stages of clean examples")
    clean = sum(len(s.actions) for s in pieces)
    roots = []
    size = clean
    branches = [(folder, trial) for folder, report in sources for trial in report["trials"]]
    for folder, trial in branches:
        step, rank = trial["step"], trial["rank"]
        path = folder / f"{step:04}-{rank}.npz"
        if file_hash(path) != trial["sha256"]:
            raise ValueError("Training branch changed")
        with np.load(path, allow_pickle=False) as archive:
            images = archive["images"]
            labels = torch.from_numpy(archive["labels"])
            damage = archive["damage"]
        if not len(labels) == trial["decisions"] == len(images) - 1 == len(damage):
            raise ValueError("Incomplete branch")
        if not len(labels):
            continue
        if int(labels[0]) != trial["first"]:
            raise ValueError("First move differs from the collection report")
        context = features(ref, step, images)
        pieces.append(
            segment(ref, images, context, labels, int(ref.labels[step]), damage, trial["stop"])
        )
        roots.append(size)
        size += len(labels)
    replay = Replay(**{k: torch.cat([getattr(p, k) for p in pieces]) for k in vars(pieces[0])})
    return replay, clean, torch.tensor(roots, dtype=torch.long)


def contrasts(data, roots):
    """Only compare different actions at exactly the same observed state."""
    if len(roots) % WIDTH:
        raise ValueError("Incomplete group of branch outcomes")
    groups = roots.view(-1, WIDTH)
    if not len(groups):
        return groups
    for source in (data.pixels, data.context, data.previous):
        if not torch.allclose(
            source[groups], source[groups[:, :1]].expand_as(source[groups]), atol=1e-5
        ):
            raise ValueError("Branch inputs differ before the tested move")
    success = data.success[groups]
    failures = data.settled[groups] & ~success
    return groups[success.any(1) & failures.any(1)]


def differences(model, data, groups):
    """Predict the value gap for each confirmed win/loss pair at a shared root."""
    ids = groups[:, 0]
    state = model.represent(data.pixels[ids], data.context[ids], data.previous[ids])
    labels = data.actions[groups]
    nxt, reward = model.transition(state.repeat_interleave(WIDTH, dim=0), labels.flatten())
    q = reward.view_as(labels) + model.discounts[labels] * model.value(nxt).view_as(labels)
    # Leave timeouts out. Do not force a ranking between two clear paths.
    pairs = (
        data.success[groups][:, :, None]
        & (data.settled[groups] & ~data.success[groups])[:, None, :]
    )
    return (q[:, :, None] - q[:, None, :])[pairs]


def rank_moves(model, data, groups):
    """Teach the dynamics and value heads to prefer a successful branch."""
    return F.softplus(-3 * differences(model, data, groups)).mean()


def unroll(model, data, ids, *, terminal_targets=False):
    """Supervise predictions at the root and after each imagined action."""
    state = model.represent(data.pixels[ids], data.context[ids], data.previous[ids])
    total = 0.0
    for k in range(DEPTH):
        t = ids + k
        logits_, value = model.predict(state)
        # Only imitate paths with a confirmed clear. Failed actions remain
        # useful for learning dynamics, reward and the cost of a mistake.
        imitation = F.cross_entropy(logits_, data.actions[t], reduction="none")
        state, reward = model.transition(state, data.actions[t])
        consistency = 1 - F.cosine_similarity(model.project(state), data.future[t])
        loss = (
            imitation * data.success[t]
            + 2 * (value - data.returns[t]).square() * data.settled[t]
            + 3 * (reward - data.rewards[t]).square() * (1 + 4 * data.rewards[t].abs())
            + consistency
        )
        if terminal_targets:
            # An action which killed the player or reached the score screen
            # has already earned its final reward. Do not bootstrap past it.
            terminal = (data.remaining[t] == 1) & data.settled[t]
            loss = loss + model.value(state).flatten().square() * terminal
        total = total + loss.sum()
        keep = data.remaining[ids] > k + 1
        if not keep.any():
            break
        ids, state = ids[keep], state[keep]
    return total


@torch.inference_mode()
def clean_plans(ref, prior, model):
    result = []
    previous = torch.cat([torch.tensor([-1]), ref.labels[:-1]])
    images = torch.from_numpy(np.stack([rgb(x) for x in ref.images]))
    for ids in torch.arange(len(images)).split(64):
        ctx = ref.clean.context[ids]
        scores = logits(prior.network, prior.head, prior.scale, ctx)
        latent = model.represent(images[ids], ctx, previous[ids])
        result.append(model.imagine(latent, scores))
    return tuple(torch.cat(x) for x in zip(*result, strict=True))


def calibrate(plan, labels, policy_weight=0.35, value_weight=5.0):
    """A global residual gain preserving the prior's clean decisions."""
    root, prior, policy, value = plan
    if not torch.equal(root[:, 0], labels):
        raise ValueError("The original policy must reproduce the clean route")
    margin = prior[:, :1] - prior
    gain = 1.0
    for change in (policy_weight * policy, policy_weight * policy + value_weight * value):
        delta = change - change[:, :1]
        mask = delta > 0
        if mask.any():
            gain = min(gain, 0.95 * float((margin[mask] / delta[mask]).min()))
    weights = (policy_weight * gain, value_weight * gain)
    if not torch.equal(select(plan, *weights), labels) or not torch.equal(
        select(plan, weights[0], 0.0), labels
    ):
        raise ValueError("Clean action regression")
    return weights


def train_world(
    ref, initial, branches, output, *, epochs=8, seed=817, threads=1, warm_start=None, timing=None
):
    if min(epochs, threads) < 1 or output.suffix != ".pt" or output.with_suffix(".json").exists():
        raise ValueError("Use positive epochs and threads and a fresh .pt and .json pair")
    source = branches / "report.json" if branches else None
    sources = []
    if source:
        report = json.loads(source.read_text())
        validate(ref, initial, report)
        sources.append((branches, report))
    else:
        # Bootstrap visual dynamics from demonstrated transitions while
        # independent simulator workers collect counterfactuals.
        report = dict(prior=file_hash(initial), trials=[])
    if timing:
        if not source:
            raise ValueError("Timing practice requires the primary training branches")
        timed = json.loads((timing / "report.json").read_text())
        validate(ref, initial, timed, timing=True)
        sources.append((timing, timed))
    prior = Controller(initial)
    package = torch.load(initial, map_location="cpu", weights_only=True)
    if (
        package["format"] != "vision-gru-v1"
        or package["parent"] != ref.fingerprint
        or prior.actions != ref.controller.actions
    ):
        raise ValueError("Expected the original frozen visual GRU")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = WorldModel(prior.actions)
    if warm_start:
        warm = torch.load(warm_start, map_location="cpu", weights_only=True)
        if (
            not source
            or warm["format"] != FORMAT
            or warm["experiment"]["prior"] != report["prior"]
            or warm["experiment"]["reference"] != ref.meta["trace"]
            or warm["experiment"]["branches"] is not None
        ):
            raise ValueError("Warm start must use only the same clean demonstration")
        model.load_state_dict(warm["world_model"])
    size = sum(p.numel() for p in model.parameters())
    frozen = sum(p.numel() for m in (prior.network, prior.head) for p in m.parameters())
    data, clean, roots = dataset(ref, sources)
    groups = contrasts(data, roots)
    print("Replay", len(data.actions), clean, len(roots), "parameters", size, frozen, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00035 if warm_start else 0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00005)
    log = []
    count = len(data.actions)
    for epoch in range(epochs):
        model.train()
        # Sample the rare counterfactual decisions and terminal steps more
        # frequently. Each training branch is contained in a single episode.
        ends = (data.remaining <= 2).nonzero().flatten()
        indices = torch.cat(
            [
                torch.randperm(count)[: min(count, 12000)],
                torch.randperm(clean) if source else torch.empty(0, dtype=torch.long),
                roots.repeat(5),
                ends.repeat(2),
            ]
        )
        loss_sum = 0.0
        for batch, ids in enumerate(indices[torch.randperm(len(indices))].split(128)):
            optimizer.zero_grad(set_to_none=True)
            loss = unroll(model, data, ids, terminal_targets=bool(source)) / (len(ids) * DEPTH)
            if len(groups) and batch % 4 == 0:
                loss = loss + 0.4 * rank_moves(model, data, groups)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ids)
        scheduler.step()
        log.append(round(loss_sum / len(indices), 5))
        print("World epoch", epoch + 1, log[-1], flush=True)
    model.eval()
    with torch.no_grad():
        pairs = differences(model, data, groups) if len(groups) else torch.empty(0)
    plan = clean_plans(ref, prior, model)
    weights = calibrate(plan, ref.labels)
    if report["prior"] != file_hash(initial):
        raise ValueError("Teacher changed during training")
    meta = dict(
        method="latent-search-v1",
        prior=report["prior"],
        branches=file_hash(source) if source else None,
        timing=file_hash(timing / "report.json") if timing else None,
        warm_start=file_hash(warm_start) if warm_start else None,
        reference=ref.meta["trace"],
        seed=seed,
        epochs=epochs,
        trainable=size,
        frozen=frozen,
        replay=count,
        clean=clean,
        branch_roots=len(roots),
        samples_per_epoch=len(indices),
        contrasting_positions=len(groups),
        training_pairs=len(pairs),
        preferred_clear=int((pairs > 0).sum()),
        loss=log,
        planning_weights=weights,
    )
    package.update(
        format=FORMAT, world_model=model.state_dict(), planning_weights=weights, experiment=meta
    )
    torch.save(package, output)
    meta["sha256"] = file_hash(output)
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Saved", output, meta, flush=True)
