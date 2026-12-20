"""Mine new visual demonstrations on training sites using the agent's own experience."""

import json
from pathlib import Path

import torch

from .trials import Workers, cases, rollout


def teacher(labels):
    # Only this training proposal has access to the original successful actions.
    actions = iter(labels)
    return lambda _: (next(actions), 0.0)


def search(game, ref, case, attempts):
    """Validate alternatives in the emulator. Never label a failed recovery as a success."""
    start = case.step + 1
    teacher_labels = ref.labels[start : start + ref.meta["horizon"]].tolist()
    result = rollout(game, ref, case, teacher(teacher_labels))
    if not result.contexts or (not result.changed and all(result.matched)):
        return None, 1
    if result.aligned:
        return result, 1
    # Perturb the first choice after the fault. Prefer plausible moves with
    # comparable duration so later actions still have a chance to synchronize.
    scores = ref.network.classify(result.contexts[0][-1])
    moves = ref.controller.actions
    duration = moves[teacher_labels[0]].frames
    pool = [i for i, m in enumerate(moves) if i != teacher_labels[0] and m.frames <= 256]
    candidates = sorted(
        pool, key=lambda i: float(scores[i]) - 0.1 * abs(moves[i].frames - duration), reverse=True
    )
    tried = 1
    for alt in candidates[: attempts - 1]:
        result = rollout(game, ref, case, teacher([alt, *teacher_labels[1:]]))
        tried += 1
        if result.aligned:
            return result, tried
    return None, tried


def harvest(ref, output, workers, attempts=2):
    if attempts < 1:
        raise ValueError("Need at least one proposal")
    jobs = list(cases(ref, "train"))
    found = []
    with Workers(workers) as pool:
        for i in range(0, len(jobs), workers * 3):
            found.extend(
                pool.run(lambda g, c: search(g, ref, c, attempts), jobs[i : i + workers * 3])
            )
            print(
                "Search",
                len(found),
                "of",
                len(jobs),
                "successful",
                sum(e is not None for e, _ in found),
                flush=True,
            )
    examples = {}
    accepted = []
    for episode, _ in found:
        if episode is None:
            continue
        site = episode.case.step
        size = len(examples)
        for j, (context, label) in enumerate(zip(episode.contexts, episode.labels, strict=True), 1):
            if (
                torch.allclose(context, ref.clean.context[site + j], atol=1e-5)
                and label == ref.labels[site + j]
            ):
                continue
            examples[context.numpy().tobytes(), label] = (context, label, site)
        if len(examples) > size:
            accepted.append(
                dict(
                    **episode.summary(),
                    examples=len(examples) - size,
                    new_move=episode.labels[0] != ref.labels[site + 1].item(),
                )
            )
    summary = dict(
        trace=ref.meta["trace"],
        reference_seed=ref.meta["seed"],
        attempts=attempts,
        faults=len(jobs),
        rollouts=sum(n for _, n in found),
        examples=len(examples),
        accepted=len(accepted),
        sites=len({e["step"] for e in accepted}),
        stages=sorted({e["stage"] for e in accepted}),
        cases=accepted,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    if not examples:
        raise ValueError("No verified new recovery examples")
    contexts, labels, steps = zip(*examples.values(), strict=True)
    torch.save(
        dict(
            context=torch.stack(contexts),
            labels=torch.tensor(labels),
            steps=list(steps),
            trace=ref.meta["trace"],
            reference_seed=ref.meta["seed"],
        ),
        output,
    )
    print("Verified", len(examples), "state-action pairs across", len(accepted), "recoveries")
