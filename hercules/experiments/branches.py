"""Collect counterfactual continuations for a latent dynamics model."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from ..agent.dataset import file_hash
from ..agent.policy import frame
from ..agent.world import measure, picture
from .stages import DECISIONS, FRAMES, outcome, prime
from .trials import Episode, Workers, cases, initial, logits, restore_position

# Disturbed examples from either route evaluation stage are off limits.
RESERVED = (1, 9)
WIDTH = 4


def practice(ref):
    # One long (nine-tick) fault per training anchor. This selection is
    # deterministic, including cases with no immediate change in the image.
    return [c for c in cases(ref, "train") if c.ticks == 9 and c.stage not in RESERVED]


def clean_trial(ref):
    audit = json.loads(Path("results/campaign.json").read_text())["trials"][0]
    if audit["trace"] != ref.meta["trace"] or not audit["won"]:
        raise ValueError("Expected the audited campaign")
    return audit


def timing_practice(ref):
    """Interrupt an active press where another legal move could finish it exactly."""
    audit = clean_trial(ref)
    for case in practice(ref):
        if audit["clear_screens"][case.stage - 1]["step"] - case.step > 80:
            continue
        move = ref.controller.actions[ref.labels[case.step]]
        pad = move.inputs()
        choices = [
            (move.frames - m.frames, i)
            for i, m in enumerate(ref.controller.actions)
            if m.inputs()[1:] == pad[1:]
            and m.inputs()[0][0] == pad[0][0]
            and 6 <= move.frames - m.frames <= move.frames // 2
        ]
        if choices:
            offset, label = min(choices, key=lambda pair: (abs(pair[0] - 12), pair))
            yield replace(case, kind="partial", ticks=offset), label


def partial(game, ref, case):
    before = restore_position(game, ref, case)
    button = ref.controller.actions[ref.labels[case.step]].inputs()[0][0]
    status, _ = game.step(((button, case.ticks),))
    changed = not np.array_equal(frame(picture(game)), ref.pixels[case.step + 1, 0].numpy())
    return Episode(case, changed, bool(status.health and measure(game).lives >= before.lives))


def proposals(actions, scores):
    """The greedy move, a timing change, and two alternatives from the prior."""
    order = scores.argsort(descending=True).tolist()
    best = order[0]
    move = actions[best]
    near = [i for i in order[1:] if actions[i].frames <= 256]
    same = [i for i in near if (actions[i].key, actions[i].direction) == (move.key, move.direction)]
    timing = min(same or near, key=lambda i: abs(actions[i].frames - move.frames))
    choices = [best, timing]
    for i in near:
        if i not in choices:
            choices.append(i)
        if len(choices) == WIDTH:
            break
    if len(choices) != WIDTH:
        raise ValueError("Too few alternatives")
    return choices


@torch.inference_mode()
def branch(game, ref, model, output, case, rank, remainder):
    policy = prime(ref, case, model)
    if remainder is None:
        _, episode = initial(game, ref, case)
    else:
        episode = partial(game, ref, case)
    w = measure(game)
    start = w.frame
    level = ref.meta["rows"][case.step - 1]["level"]
    stop = outcome(w, w, level, game.last_image, episode.survived)
    frames, labels, damage = [], [], []
    while not stop:
        image = picture(game)
        proposed = policy.choose(image)
        label = ref.index[proposed]
        if not labels:
            scores = logits(policy.network, policy.head, policy.scale, policy.history)[0]
            options = proposals(policy.actions, scores)
            if remainder is not None and remainder not in options:
                options[-1] = remainder
            label = options[rank]
        move = policy.actions[label]
        if len(labels) >= DECISIONS or w.frame - start + move.frames > FRAMES:
            stop = "limit"
            break
        status, _ = game.step(move.inputs())
        previous, w = w, measure(game)
        frames.append(image)
        labels.append(label)
        damage.append(max(0, previous.health - w.health))
        stop = outcome(previous, w, level, game.last_image, bool(status.health))
    name = f"{case.step:04}-{rank}"
    # Keep actual RGB observations, including the terminal one. No RAM features
    # are included in the input. Damage and terminal events are target labels.
    path = output / f"{name}.npz"
    np.savez(
        path,
        images=np.stack([*frames, picture(game)]),
        labels=np.asarray(labels, dtype=np.int64),
        damage=np.asarray(damage, dtype=np.int64),
    )
    if stop == "clear" and not cv2.imwrite(
        str(output / f"{name}.png"), game.last_image[:, :, ::-1]
    ):
        raise OSError(name)
    record = dict(
        step=case.step,
        stage=case.stage,
        kind=case.kind,
        ticks=case.ticks,
        rank=rank,
        changed=episode.changed,
        first=labels[0] if labels else None,
        stop=stop,
        frames=w.frame - start,
        decisions=len(labels),
        sha256=file_hash(path),
    )
    print(name, stop, len(labels), w.frame - start, flush=True)
    if remainder is not None:
        record["remainder"] = remainder
    return record


def collect(ref, model, output, workers, *, timing=False):
    model, output = Path(model), Path(output)
    fingerprint = file_hash(model)
    checkpoint = torch.load(model, map_location="cpu", weights_only=True)
    if checkpoint["format"] != "vision-gru-v1" or checkpoint["parent"] != ref.fingerprint:
        raise ValueError("Collection needs a GRU from the reference CNN")
    output.mkdir(parents=True, exist_ok=False)
    positions = timing_practice(ref) if timing else ((case, None) for case in practice(ref))
    jobs = [(case, rank, remainder) for case, remainder in positions for rank in range(WIDTH)]
    with Workers(workers) as pool:
        rows = pool.run(lambda game, job: branch(game, ref, model, output, *job), jobs)
    if file_hash(model) != fingerprint:
        raise ValueError("Teacher checkpoint changed")
    report = dict(
        protocol="partial-outcomes-v1" if timing else "branch-outcomes-v1",
        reference=ref.meta["trace"],
        seed=ref.meta["seed"],
        prior=fingerprint,
        reserved=RESERVED,
        width=WIDTH,
        trials=rows,
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Collected", len(rows), "branches", sum(r["decisions"] for r in rows), "decisions")
