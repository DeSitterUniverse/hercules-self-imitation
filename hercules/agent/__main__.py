"""Train from power-on and evaluate visual policies on the original game disc."""

from argparse import ArgumentParser
from datetime import datetime

from . import DEFAULT_MODEL, MODES


def main(argv=None):
    parser = ArgumentParser(prog="python -m hercules", description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    p = subs.add_parser("play", help="Start the trained model on a fresh console")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--gpu", action="store_true", help="Run visual inference on DirectML")
    p.add_argument("--mode", choices=MODES, default="classic")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--speed", type=float, default=1)
    p.add_argument("--decisions", type=int)
    p.add_argument("--folder")
    p = subs.add_parser(
        "learn", help="Explore to the ending, train a policy and verify it from BIOS"
    )
    p.add_argument("folder")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rounds", type=int, default=500, help="Search rounds per batch")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batches", type=int, help="Pause after this many exploration batches")
    p.add_argument("--runs", type=int, default=3, help="Full games required for verification")
    p = subs.add_parser("search", help="Run or resume autonomous exploration")
    p.add_argument("folder")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--revisit", action="store_true", help="Start by exploring earlier decisions")
    p = subs.add_parser("collect", help="Check a branch and extract visual training examples")
    p.add_argument("source", help="Exploration directory or checkpoint JSON")
    p.add_argument("output", help="Destination .npz")
    p.add_argument("--prefix", help="Reuse a checked training prefix of this branch")
    p = subs.add_parser("fit", help="Fit a Classic CNN on one verified campaign")
    p.add_argument("output")
    p.add_argument("dataset")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=28)
    p = subs.add_parser("train", help="Train the Adaptive head and save both modes together")
    p.add_argument("folder")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--audit", default="results/classic-cpu.json")
    p.add_argument("--reference", help="Reuse or create a local practice folder")
    p.add_argument("--workers", type=int, default=6)
    p = subs.add_parser("benchmark", help="Compare both modes through actual stage completion")
    p.add_argument("folder")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--mode", choices=MODES, help="Run only this mode")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--reference", help="Reuse or create a local practice folder")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--suite",
        choices=("all", "campaign", "routes", "stages", "nearby", "reverse"),
        default="all",
    )
    boot = p.add_mutually_exclusive_group()
    boot.add_argument("--boot-point", help="Replay one named route handoff from BIOS")
    boot.add_argument("--boot-step", type=int, help="Replay one stage test site from BIOS")
    p = subs.add_parser("audit", help="Check saved forward-only reports and end cards")
    p.add_argument("model")
    p.add_argument("folder")
    p.add_argument("datasets", nargs="*", help="Compare with the original training examples")
    p = subs.add_parser("eval", help="Run one or more forward-only games from BIOS")
    p.add_argument("model")
    p.add_argument("folder")
    p.add_argument("--decisions", type=int, help="Upper bound, defaults to the model horizon")
    p.add_argument("--gpu", action="store_true", help="Run visual inference on DirectML")
    p.add_argument("--mode", choices=MODES, default="classic")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--workers", type=int, default=1, help="Parallel independent emulators")
    args = parser.parse_args(argv)
    if args.action == "learn":
        from .learn import learn

        if (
            args.workers < 2
            or min(args.rounds, args.runs) < 1
            or args.batches is not None
            and args.batches < 1
        ):
            parser.error("Need at least two workers and positive rounds, batches and runs")
        learn(args.folder, args.workers, args.rounds, args.seed, args.batches, args.runs)
    elif args.action == "search":
        from .search import train

        if args.workers < 2 or args.rounds < 1:
            parser.error("Need at least two workers and one round")
        train(args.folder, args.workers, args.rounds, args.seed, args.revisit)
    elif args.action == "collect":
        from .dataset import collect

        collect(args.source, args.output, args.prefix)
    elif args.action == "fit":
        from .policy import train

        if min(args.epochs, args.threads) < 1:
            parser.error("Epochs and thread count must be positive")
        train(args.dataset, args.output, args.epochs, args.threads, args.seed)
    elif args.action in ("train", "benchmark"):
        if args.workers < 1:
            parser.error("Need at least one emulator worker")
        if args.action == "train":
            from ..experiments.adapt import train

            train(args.folder, args.model, args.audit, args.workers, args.reference)
        else:
            from ..experiments.benchmark import benchmark

            if args.boot_point is not None and args.suite != "routes":
                parser.error("--boot-point requires --suite routes")
            if args.boot_step is not None and args.suite not in ("stages", "nearby", "reverse"):
                parser.error("--boot-step requires a stage test suite")
            benchmark(
                args.folder,
                args.model,
                (args.mode,) if args.mode else MODES,
                args.workers,
                args.gpu,
                args.suite,
                args.reference,
                args.boot_point,
                args.boot_step,
            )
    elif args.action == "audit":
        from .audit import audit

        audit(args.model, args.folder, args.datasets)
    elif args.action in ("eval", "play"):
        from .evaluate import evaluate

        if args.decisions is None:
            from .policy import Controller

            args.decisions = Controller(args.model, mode=args.mode).horizon
        if args.action == "play":
            args.speed = None if args.headless else args.speed
            args.folder = args.folder or datetime.now().strftime("runs/play-%Y%m%d-%H%M%S-%f")
            args.runs = args.workers = 1
        else:
            args.speed = None
        if min(args.decisions, args.runs, args.workers) < 1:
            parser.error("Use positive run lengths")
        try:
            evaluate(
                args.model,
                args.folder,
                args.decisions,
                args.runs,
                mode=args.mode,
                speed=args.speed,
                workers=args.workers,
                gpu=args.gpu,
            )
        except KeyboardInterrupt:
            if args.speed is None:
                raise
            print("Playback closed.")


if __name__ == "__main__":
    main()
