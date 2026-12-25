"""Paired local rollouts from training snapshots, separate from the campaign evaluator."""

from __future__ import annotations

import hashlib
import json
import zlib
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from queue import SimpleQueue

import numpy as np
import torch

from ..agent.dataset import file_hash
from ..agent.policy import Controller, frame
from ..agent.temporal import advance
from ..agent.world import measure, picture
from ..sim import Game, Paths
from ..verify import check_files
from .disturb import disturb
from .reference import KINDS


@dataclass(frozen=True)
class Case:
    step: int
    stage: int
    kind: str
    ticks: int
    sha256: str
    anchor: int | None = None


def cases(reference, split):
    if split not in ("train", "test", "control"):
        raise ValueError("Unknown split")
    for anchor in reference.meta["anchors"]:
        if split != "control" and anchor["split"] != split:
            continue
        for kind in KINDS if split != "control" else ["clean"]:
            if split == "train":
                ticks = 9 if kind == anchor["kind"] else 3
            else:
                ticks = 6 if split == "test" else 0
            yield Case(anchor["step"], anchor["stage"], kind, ticks, anchor["sha256"])


class Workers:
    """One core per worker. Each scheduled job has exclusive use of its core."""

    def __init__(self, count):
        if count < 1:
            raise ValueError("Need at least one emulator")
        self.count = count

    def __enter__(self):
        paths = Paths.local()
        check_files(paths)
        with ExitStack() as stack:
            self.pool = stack.enter_context(ThreadPoolExecutor(self.count))
            self.games = [stack.enter_context(Game(paths, boot=True)) for _ in range(self.count)]
            self.stack = stack.pop_all()
        return self

    def __exit__(self, *args):
        self.stack.close()

    def run(self, fn, jobs):
        # Stage remainders vary from a few moves to hundreds. Let each idle
        # emulator take the next case, then restore the original report order.
        queue = SimpleQueue()
        for item in enumerate(jobs):
            queue.put(item)
        for _ in self.games:
            queue.put(None)

        def process(game):
            return [(idx, fn(game, job)) for idx, job in iter(queue.get, None)]

        futures = [self.pool.submit(process, game) for game in self.games]
        # Do not close another thread's emulator if one of the jobs fails.
        wait(futures)
        return [value for _, value in sorted(pair for f in futures for pair in f.result())]


@dataclass
class Episode:
    case: Case
    changed: bool
    survived: bool
    matched: list[bool] = field(default_factory=list)
    contexts: list[torch.Tensor] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    old_logp: list[float] = field(default_factory=list)
    overrun: bool = False
    first_late_change: int | None = None

    @property
    def deviated(self):
        return self.changed or self.first_late_change is not None

    @property
    def aligned(self):
        return (
            self.survived and not self.overrun and len(self.matched) >= 3 and all(self.matched[-3:])
        )

    def summary(self):
        return dict(
            step=self.case.step,
            stage=self.case.stage,
            kind=self.case.kind,
            ticks=self.case.ticks,
            changed=self.changed,
            first_visual_change=0 if self.changed else self.first_late_change,
            aligned=self.aligned,
            survived=self.survived,
            overrun=self.overrun,
            decisions=len(self.labels),
            matching_views=sum(self.matched),
            reward=round(sum(self.rewards), 4),
        )


def compare(reference, step, image, world):
    """Reward observable agreement. This is not an assertion about hidden emulator state."""
    expected = reference.meta["rows"][step]
    target = reference.pixels[step + 1, 0].numpy()
    visible = np.array_equal(image, target)
    fields = ("level", "phase", "mode", "scene", "x", "y", "z", "hp", "lives", "bag")
    state = {**world.summary(), **world.engine()}
    match = visible and all(state[k] == expected[k] for k in fields)
    difference = float(np.abs(image.astype(np.int16) - target).mean())
    reward = 1 - min(2, difference / 24) + 2 * match
    reward -= max(0, expected["hp"] - world.health) / 128
    if expected["level"] != world.level or expected["mode"] != world.mode:
        reward -= 1
    return visible, match, reward


def restore_position(game, ref, case):
    anchor = case.step if case.anchor is None else case.anchor
    saved = (ref.folder / f"{anchor}.z").read_bytes()
    if hashlib.sha256(saved).hexdigest() != case.sha256:
        raise ValueError("Snapshot integrity error")
    game.resume(zlib.decompress(saved))
    for i in range(anchor, case.step):
        game.step(ref.controller.actions[ref.labels[i]].inputs())
        if not np.array_equal(picture(game), ref.images[i + 1]):
            raise ValueError("Snapshot diverged before the new disturbance")
    before = ref.meta["rows"][case.step - 1]
    w = measure(game)
    if any(before[k] != v for k, v in {**w.summary(), **w.engine()}.items()):
        raise ValueError("Snapshot does not match the reference")
    return w


def initial(game, ref, case):
    w = restore_position(game, ref, case)
    return inject(game, ref, case, w, ref.controller.actions[ref.labels[case.step]].inputs())


def inject(game, ref, case, before, action):
    if case.kind != "clean":
        action = disturb(action, case.kind, case.ticks)
    status, _ = game.step(action)
    after = measure(game)
    image = frame(picture(game))
    visible, match, _ = compare(ref, case.step, image, after)
    if case.kind == "clean" and not match:
        raise ValueError("Unperturbed snapshot failed to reproduce the reference")
    return image, Episode(case, not visible, bool(status.health and after.lives >= before.lives))


@torch.no_grad()
def rollout(game, ref, case, choose):
    """Inject a single fault. After that, the selector receives visual features only."""
    image, episode = initial(game, ref, case)
    if not episode.survived:
        return episode
    stack = ref.pixels[case.step]
    context = ref.clean.context[case.step : case.step + 1]
    lives = ref.meta["rows"][case.step - 1]["lives"]
    for offset in range(1, ref.meta["horizon"] + 1):
        step = case.step + offset
        stack = torch.cat((torch.from_numpy(image)[None], stack[:2]))
        feature, _ = ref.network(stack[None])
        context = advance(context, feature)
        label, logp = choose(context)
        move = ref.controller.actions[label]
        episode.contexts.append(context[0])
        episode.labels.append(label)
        episode.old_logp.append(logp)
        if move.frames > 300:
            # The policy selected a long loading/credits wait during play.
            episode.overrun = True
            episode.rewards.append(-5.0)
            break
        status, _ = game.step(move.inputs())
        after = measure(game)
        image = frame(picture(game))
        visible, match, reward = compare(ref, step, image, after)
        if not visible and not episode.changed and episode.first_late_change is None:
            episode.first_late_change = offset
        episode.matched.append(match)
        if not status.health or after.lives < lives:
            episode.rewards.append(-5.0)
            episode.survived = False
            break
        lives = after.lives
        episode.rewards.append(reward)
    return episode


def logits(net, head, scale, context):
    scores = net.classify(context[:, -1])
    if head is not None:
        scores = scores + scale * head(context[:, :-1])
    return scores


def aggregate(episodes):
    changed = [e for e in episodes if e.changed]
    return dict(
        trials=len(episodes),
        changed=len(changed),
        aligned=sum(e.aligned for e in episodes),
        recovered=sum(e.aligned for e in changed),
        delayed_changes=sum(not e.changed and e.deviated for e in episodes),
        delayed_recoveries=sum(not e.changed and e.deviated and e.aligned for e in episodes),
        survived=sum(e.survived and not e.overrun for e in episodes),
        changed_survived=sum(e.survived and not e.overrun for e in changed),
        overrun=sum(e.overrun for e in episodes),
        mean_reward=round(sum(sum(e.rewards) for e in episodes) / max(1, len(episodes)), 3),
    )


def score(reference, model, pool, split):
    model = Path(model)
    c = Controller(model)
    if c.planner is not None:
        raise ValueError("The feature-only benchmark cannot run search. Use stages or routes.")
    if c.actions != reference.controller.actions or any(
        not torch.equal(x, y)
        for x, y in zip(
            c.network.state_dict().values(), reference.network.state_dict().values(), strict=True
        )
    ):
        raise ValueError("The comparison requires the same frozen visual encoder and actions")
    scale = getattr(c, "scale", 0.0)

    def policy(context):
        return int(logits(c.network, c.head, scale, context).argmax(1).item()), 0.0

    with torch.no_grad():
        clean = torch.cat(
            [logits(c.network, c.head, scale, x) for x in reference.clean.context.split(64)]
        )
    if not torch.equal(clean.argmax(1), reference.labels):
        raise ValueError("Policy failed the clean action regression check")
    episodes = pool.run(
        lambda g, case: rollout(g, reference, case, policy), cases(reference, split)
    )
    if not episodes:
        raise ValueError("Empty experiment split")
    if split == "control" and any(
        e.changed or not e.aligned or not all(e.matched) for e in episodes
    ):
        raise ValueError("Clean controls failed")
    summary = aggregate(episodes)
    print(model.name, split, summary, flush=True)
    return dict(
        model=model.name,
        sha256=file_hash(model),
        split=split,
        summary=summary,
        by_kind={
            kind: aggregate([e for e in episodes if e.case.kind == kind])
            for kind in sorted({e.case.kind for e in episodes})
        },
        trials=[e.summary() for e in episodes],
    )


def benchmark(reference, models, output, workers):
    with Workers(workers) as pool:
        control = score(reference, reference.checkpoint, pool, "control")
        results = [score(reference, m, pool, "test") for m in models]

    def faults(r):
        return [(t["step"], t["kind"], t["ticks"], t["changed"]) for t in r["trials"]]

    if any(faults(r) != faults(results[0]) for r in results):
        raise ValueError("Unpaired trial sets")
    report = dict(
        protocol="local-snapshot-v1",
        reference=reference.meta["trace"],
        seed=reference.meta["seed"],
        horizon=reference.meta["horizon"],
        controls=control["summary"],
        policies=results,
    )
    Path(output).write_text(json.dumps(report, indent=2) + "\n")
