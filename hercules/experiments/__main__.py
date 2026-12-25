"""Generate practice states, train visual policies, and run paired recovery tests."""

from argparse import ArgumentParser
from pathlib import Path

from .adapt import adapt
from .branches import collect
from .discovery import discover
from .diversify import diversify, drift
from .finish import finish
from .forward import stress
from .learning import Reference, fit
from .overlap import overlap
from .ppo import tune
from .profile import profile
from .recovery import harvest
from .reference import prepare
from .rescue import collect as collect_rescues
from .routes import candidates, play_routes, reserve_routes
from .stages import stages
from .transfer import transfer
from .trials import benchmark
from .world_training import train_world


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("checkpoints/campaign.pt"))
    commands = parser.add_subparsers(dest="task", required=True)
    p = commands.add_parser("prepare", help="Run from BIOS and build a local practice archive")
    p.add_argument("folder", type=Path)
    p.add_argument("--audit", type=Path, default=Path("results/campaign.json"))
    p.add_argument("--seed", type=int, default=115)
    p = commands.add_parser("discover", help="Run empty searches under one frame cap per seed")
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--frames", type=int, default=200_000)
    for task, description in [
        ("harvest", "Search for validated recoveries at training sites"),
        ("branches", "Collect counterfactual emulator rollouts from training positions"),
        ("world", "Train an action-conditioned world model with latent search"),
        ("practice", "Collect variable timing and paired recovery outcomes"),
        ("profile", "Compare DirectML and CPU actions, execution providers and latency"),
        ("reserve", "Freeze held-out handoffs on verified alternate paths"),
        ("routes", "Compare controllers from the same alternate paths"),
        ("candidates", "Check the planner's proposals against unambiguous donor moves"),
        ("overlap", "Compare route views and histories to the planner's training data"),
        ("diversify", "Compose alternate demonstrations from the harvest report"),
        ("drift", "Check whether the same local changes affect later views"),
        ("fit", "Train a GRU on CNN features, optionally including recoveries"),
        ("adapt", "Fine-tune a GRU on shifted views and verified recoveries"),
        ("ppo", "Fine-tune the recurrent head with on-policy emulator rollouts"),
        ("benchmark", "Compare models on held-out faults with paired clean controls"),
        ("stages", "Play every test fault and control to a visible clear or failure"),
        ("finish", "Replay stage differences from BIOS and keep playing to the ending"),
        ("stress", "Inject one fault after boot, then play 64 more decisions"),
        ("transfer", "Hand over control on an alternate, verified stage continuation"),
    ]:
        p = commands.add_parser(task, help=description)
        p.add_argument("reference", type=Path, help="Practice directory or reference.npz")
        p.add_argument("output", type=Path)
        if task not in ("fit", "adapt", "world", "candidates", "overlap", "profile"):
            p.add_argument("--workers", type=int, default=6)
        if task == "harvest":
            p.add_argument("--attempts", type=int, default=2)
        if task in ("branches", "world", "overlap", "practice"):
            p.add_argument("--initial", type=Path, default=Path("checkpoints/adapt.pt"))
        if task in ("routes", "candidates", "stages", "finish"):
            p.add_argument("--gpu", action="store_true", help="Use DirectML for evaluated policies")
        if task == "reserve":
            suite = p.add_mutually_exclusive_group()
            suite.add_argument(
                "--fresh", action="store_true", help="Use three additional donor paths"
            )
            suite.add_argument(
                "--interrupted", action="store_true", help="Hand over during a press"
            )
        if task == "branches":
            p.add_argument("--partial", action="store_true", help="Branch partway through moves")
        if task == "world":
            p.add_argument("--branches", type=Path, help="Omit to pretrain on clean play alone")
            p.add_argument("--timing", type=Path, help="Extra outcomes from interrupted moves")
            p.add_argument("--warm-start", type=Path)
            p.add_argument("--epochs", type=int, default=8)
            p.add_argument("--seed", type=int, default=817)
            p.add_argument("--threads", type=int, default=1)
        if task in ("routes", "candidates", "overlap"):
            p.add_argument("--bank", type=Path, required=True)
        if task == "profile":
            p.add_argument("--bank", type=Path, action="append", required=True)
            p.add_argument("models", nargs="+", type=Path)
        if task in ("candidates", "overlap"):
            p.add_argument("model", type=Path)
        if task == "overlap":
            p.add_argument("--branches", type=Path, required=True)
            p.add_argument("--timing", type=Path, required=True)
            p.add_argument("--corrections", type=Path, required=True)
        if task == "routes":
            p.add_argument("--boot-point", action="append", help="Repeat a named handoff from BIOS")
            p.add_argument(
                "--swap-at",
                type=int,
                help="Toggle planning for one zero-based decision after handoff",
            )
            p.add_argument("--no-search", action="store_true", help="Disable latent rollouts only")
            p.add_argument("models", nargs="+", type=Path)
        if task == "finish":
            p.add_argument("--reports", type=Path, required=True, help="Primary stages directory")
        if task == "stages":
            suite = p.add_mutually_exclusive_group()
            suite.add_argument(
                "--reverse", action="store_true", help="Use new horizontal reversals"
            )
            suite.add_argument(
                "--nearby-step", type=int, help="Repeat faults later in a reserved window"
            )
            p.add_argument("--boot-step", type=int, help="Repeat one test site directly from BIOS")
        if task in ("diversify", "drift"):
            p.add_argument("--report", type=Path, required=True)
            p.add_argument("--seed", type=int, default=57)
        if task == "diversify":
            p.add_argument(
                "--match-ram", action="store_true", help="Require exact final MainRAM equality"
            )
        if task in ("fit", "adapt"):
            p.add_argument("--corrections", type=Path, required=task == "adapt")
            p.add_argument("--epochs", type=int, default=32 if task == "adapt" else 40)
            p.add_argument("--seed", type=int, default=421 if task == "adapt" else 154)
        if task == "adapt":
            p.add_argument("--initial", type=Path, default=Path("checkpoints/history.pt"))
        if task == "ppo":
            p.add_argument("--initial", type=Path, required=True)
            p.add_argument("--corrections", type=Path)
            p.add_argument("--updates", type=int, default=8)
            p.add_argument("--batch", type=int, default=20)
            p.add_argument("--seed", type=int, default=165)
        if task == "transfer":
            p.add_argument("--donor", type=Path, default=Path("checkpoints/branches.pt"))
            p.add_argument("--seed", type=int, default=1)
        if task in ("benchmark", "stress", "transfer", "stages", "finish"):
            p.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.task == "prepare":
        return prepare(args.folder, args.base, args.audit, args.seed)
    if args.task == "discover":
        return discover(args.output, args.seeds, args.workers, args.frames)
    source = args.reference
    if source.is_dir():
        source = source / "reference.npz"
    protected = [source, args.base, *getattr(args, "models", [])]
    for key in ("corrections", "initial", "model", "warm_start"):
        if getattr(args, key, None):
            protected.append(getattr(args, key))
    if args.output.resolve() in {p.resolve() for p in protected} or args.output.exists():
        parser.error("Use a new output path to preserve existing models and measurements")
    if args.task in ("harvest", "ppo") and (
        args.output.suffix != ".pt" or args.output.with_suffix(".json").exists()
    ):
        parser.error("Provide an unused .pt path with room for the .json log")
    if (
        args.task
        in ("benchmark", "stress", "transfer", "drift", "candidates", "overlap", "profile")
        and args.output.suffix != ".json"
    ):
        parser.error("Use a .json report path")
    if args.task == "diversify" and (
        args.output.suffix != ".npz" or args.output.with_suffix(".json").exists()
    ):
        parser.error("Use a new .npz path with room for a .json manifest")
    ref = Reference(source, args.base)
    if args.task != "fit" and not ref.meta:
        parser.error("The command requires a practice archive created by prepare")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "harvest":
        harvest(ref, args.output, args.workers, args.attempts)
    elif args.task == "branches":
        collect(ref, args.initial, args.output, args.workers, timing=args.partial)
    elif args.task == "practice":
        collect_rescues(ref, args.initial, args.output, args.workers)
    elif args.task == "profile":
        profile(ref, args.models, args.bank, args.output)
    elif args.task == "world":
        train_world(
            ref,
            args.initial,
            args.branches,
            args.output,
            epochs=args.epochs,
            seed=args.seed,
            threads=args.threads,
            warm_start=args.warm_start,
            timing=args.timing,
        )
    elif args.task == "reserve":
        reserve_routes(
            ref, args.output, args.workers, fresh=args.fresh, interrupted=args.interrupted
        )
    elif args.task == "candidates":
        candidates(ref, args.bank, args.model, args.output, gpu=args.gpu)
    elif args.task == "overlap":
        overlap(
            ref,
            args.model,
            args.bank,
            args.initial,
            args.corrections,
            args.branches,
            args.timing,
            args.output,
        )
    elif args.task == "routes":
        play_routes(
            ref,
            args.bank,
            args.models,
            args.output,
            args.workers,
            lookahead=not args.no_search,
            boot_points=args.boot_point,
            swap_at=args.swap_at,
            gpu=args.gpu,
        )
    elif args.task == "finish":
        finish(ref, args.models, args.reports, args.output, args.workers, gpu=args.gpu)
    elif args.task == "stages":
        stages(
            ref,
            args.models,
            args.output,
            args.workers,
            reverse=args.reverse,
            nearby_step=args.nearby_step,
            boot_step=args.boot_step,
            gpu=args.gpu,
        )
    elif args.task == "diversify":
        diversify(ref, args.report, args.output, args.workers, args.seed, match_ram=args.match_ram)
    elif args.task == "drift":
        drift(ref, args.report, args.output, args.workers, args.seed)
    elif args.task == "fit":
        fit(ref, args.output, corrections=args.corrections, epochs=args.epochs, seed=args.seed)
    elif args.task == "adapt":
        adapt(ref, args.initial, args.corrections, args.output, epochs=args.epochs, seed=args.seed)
    elif args.task == "ppo":
        tune(
            ref,
            args.initial,
            args.output,
            args.workers,
            updates=args.updates,
            batch=args.batch,
            seed=args.seed,
            corrections=args.corrections,
        )
    elif args.task == "stress":
        stress(ref, args.models, args.output, args.workers)
    elif args.task == "transfer":
        transfer(ref, args.models, args.output, args.workers, args.donor, args.seed)
    else:
        benchmark(ref, args.models, args.output, args.workers)


if __name__ == "__main__":
    main()
