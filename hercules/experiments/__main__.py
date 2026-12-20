"""Generate practice states, train visual policies, and run paired recovery tests."""

from argparse import ArgumentParser
from pathlib import Path

from .diversify import diversify, drift
from .forward import stress
from .learning import Reference, fit
from .ppo import tune
from .recovery import harvest
from .reference import prepare
from .transfer import transfer
from .trials import benchmark


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("checkpoints/campaign.pt"))
    commands = parser.add_subparsers(dest="task", required=True)
    p = commands.add_parser("prepare", help="Run from BIOS and build a local practice archive")
    p.add_argument("folder", type=Path)
    p.add_argument("--audit", type=Path, default=Path("results/campaign.json"))
    p.add_argument("--seed", type=int, default=115)
    for task, description in [
        ("harvest", "Search for validated recoveries at training sites"),
        ("diversify", "Compose alternate demonstrations from the harvest report"),
        ("drift", "Check whether the same local changes affect later views"),
        ("fit", "Train a GRU on CNN features, optionally including recoveries"),
        ("ppo", "Fine-tune the recurrent head with on-policy emulator rollouts"),
        ("benchmark", "Compare models on held-out faults with paired clean controls"),
        ("stress", "Inject one fault after boot, then play 64 more decisions"),
        ("transfer", "Hand over control on an alternate, verified stage continuation"),
    ]:
        p = commands.add_parser(task, help=description)
        p.add_argument("reference", type=Path, help="Practice directory or reference.npz")
        p.add_argument("output", type=Path)
        if task != "fit":
            p.add_argument("--workers", type=int, default=6)
        if task == "harvest":
            p.add_argument("--attempts", type=int, default=2)
        if task in ("diversify", "drift"):
            p.add_argument("--report", type=Path, required=True)
            p.add_argument("--seed", type=int, default=57)
        if task == "diversify":
            p.add_argument(
                "--match-ram", action="store_true", help="Require exact final MainRAM equality"
            )
        if task == "fit":
            p.add_argument("--corrections", type=Path)
            p.add_argument("--epochs", type=int, default=40)
            p.add_argument("--seed", type=int, default=154)
        if task == "ppo":
            p.add_argument("--initial", type=Path, required=True)
            p.add_argument("--updates", type=int, default=8)
            p.add_argument("--batch", type=int, default=20)
            p.add_argument("--seed", type=int, default=165)
        if task == "transfer":
            p.add_argument("--donor", type=Path, default=Path("checkpoints/branches.pt"))
            p.add_argument("--seed", type=int, default=1)
        if task in ("benchmark", "stress", "transfer"):
            p.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.task == "prepare":
        return prepare(args.folder, args.base, args.audit, args.seed)
    source = args.reference
    if source.is_dir():
        source = source / "reference.npz"
    protected = [source, args.base, *getattr(args, "models", [])]
    for key in ("corrections", "initial"):
        if getattr(args, key, None):
            protected.append(getattr(args, key))
    if args.output.resolve() in {p.resolve() for p in protected} or args.output.exists():
        parser.error("Use a new output path to preserve existing models and measurements")
    if args.task in ("harvest", "ppo") and (
        args.output.suffix != ".pt" or args.output.with_suffix(".json").exists()
    ):
        parser.error("Provide an unused .pt path with room for the .json log")
    if args.task in ("benchmark", "stress", "transfer", "drift") and args.output.suffix != ".json":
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
    elif args.task == "diversify":
        diversify(ref, args.report, args.output, args.workers, args.seed, match_ram=args.match_ram)
    elif args.task == "drift":
        drift(ref, args.report, args.output, args.workers, args.seed)
    elif args.task == "fit":
        fit(ref, args.output, corrections=args.corrections, epochs=args.epochs, seed=args.seed)
    elif args.task == "ppo":
        tune(
            ref,
            args.initial,
            args.output,
            args.workers,
            updates=args.updates,
            batch=args.batch,
            seed=args.seed,
        )
    elif args.task == "stress":
        stress(ref, args.models, args.output, args.workers)
    elif args.task == "transfer":
        transfer(ref, args.models, args.output, args.workers, args.donor, args.seed)
    else:
        benchmark(ref, args.models, args.output, args.workers)


if __name__ == "__main__":
    main()
