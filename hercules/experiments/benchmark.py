"""Compare Classic and Adaptive on the same campaign, routes and input errors."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..agent.audit import audit
from ..agent.dataset import file_hash
from ..agent.evaluate import evaluate
from ..agent.policy import Controller
from ..sim import Game, Paths
from ..verify import check_files
from . import routes, stages
from .reference import reference
from .trials import Workers


def campaign(model, root, modes, gpu):
    for mode in modes:
        folder = root / mode
        policy = Controller(model, mode=mode)
        evaluate(model, folder, policy.horizon, mode=mode, gpu=gpu)
        audit(model, folder, [])


def summarize_routes(rows):
    def counts(items):
        return dict(clears=sum(t["stop"] == "clear" for t in items), starts=len(items))

    return {
        "total": counts(rows),
        **{
            key: counts([t for t in rows if t["group"] == key])
            for key in dict.fromkeys(t["group"] for t in rows)
        },
    }


def play_routes(ref, model, folders, workers, gpu, boot_point):
    paths = routes.routes(ref)
    if boot_point:
        matches = [
            (route, point)
            for route in paths
            for point in route["starts"]
            if point["name"] == boot_point
        ]
        if len(matches) != 1:
            raise ValueError("Unknown handoff")
        result = {}
        for mode, folder in folders.items():
            with Game(Paths.local(), forward_only=True) as game:
                start = routes.from_boot(game, ref, *matches[0])
                result[mode] = [routes.assess(game, start, model, mode, folder, gpu)]
        return result

    with Workers(workers) as pool:
        groups = pool.run(lambda game, route: routes.record(game, ref, route), paths)
        jobs = [(s, mode) for group in groups for s in group for mode in folders]

        def trial(game, job):
            start, mode = job
            return routes.assess(game, start, model, mode, folders[mode], gpu)

        rows = pool.run(trial, jobs)
    return {mode: rows[i :: len(folders)] for i, mode in enumerate(folders)}


def play_stages(ref, model, folders, workers, gpu, suite, boot_step):
    if suite == "reverse":
        cases = list(stages.reversals(ref))
    elif suite == "nearby":
        cases = list(stages.nearby_cases(ref, 270))
    else:
        cases = list(stages.assessment_cases(ref))
    if boot_step is None:
        with Workers(workers) as pool:
            rows = pool.run(lambda g, c: stages.play(g, ref, c, model, folders, gpu), cases)
        return {mode: [row[mode] for row in rows] for mode in folders}

    selected = [c for c in cases if c.step == boot_step]
    if not selected:
        raise ValueError("Unknown disturbance site")

    def trial(case, mode):
        with Game(Paths.local(), forward_only=True) as game:
            return stages.from_boot(game, ref, case, model, mode, folders, gpu)

    with ThreadPoolExecutor(workers) as pool:
        tasks = {mode: [pool.submit(trial, c, mode) for c in selected] for mode in folders}
        return {mode: [t.result() for t in results] for mode, results in tasks.items()}


def benchmark(
    output, model, modes, workers, gpu, suite, practice=None, boot_point=None, boot_step=None
):
    output, model = Path(output), Path(model)
    fingerprint = file_hash(model)
    check_files(Paths.local())
    output.mkdir(parents=True, exist_ok=False)
    if suite in ("all", "campaign"):
        campaign(model, output / "campaign", modes, gpu)
        if suite == "campaign":
            return
    ref = reference(practice or output / "reference")
    for name in ("routes", "stages") if suite == "all" else (suite,):
        folders = {mode: output / name / mode for mode in modes}
        for folder in folders.values():
            folder.mkdir(parents=True)
        if name == "routes":
            results = play_routes(ref, model, folders, workers, gpu, boot_point)
            summarize = summarize_routes
        else:
            results = play_stages(ref, model, folders, workers, gpu, name, boot_step)
            summarize = stages.summarize
        if file_hash(model) != fingerprint:
            raise ValueError("Checkpoint changed during evaluation")
        for mode, rows in results.items():
            report = dict(
                suite=name,
                mode=mode,
                model=model.name,
                sha256=fingerprint,
                reference=ref.meta["trace"],
                seed=ref.meta["seed"],
                forward_only=bool(boot_point or boot_step is not None),
                decision_limit=stages.DECISIONS,
                frame_limit=stages.FRAMES,
                outcomes=dict(Counter(t["stop"] for t in rows)),
                summary=summarize(rows),
                trials=rows,
            )
            if name == "routes":
                report["fixture"] = file_hash(routes.FIXTURE)
            if gpu:
                report["backend"] = Controller(model, mode=mode, gpu=True).backend
            (folders[mode] / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(mode, name, report["summary"], flush=True)
