"""Train from power-on and evaluate visual policies on the original game disc."""

from argparse import ArgumentParser
from datetime import datetime


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    p = subs.add_parser("play", help="Start the trained model on a fresh console")
    p.add_argument("--model", default="checkpoints/campaign.pt")
    p.add_argument("--gpu", action="store_true", help="Run visual inference on DirectML")
    p.add_argument("--sample-seed", type=int, help="Sample among learned alternatives")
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
    p = subs.add_parser("fit", help="Train an image policy on self-generated examples")
    p.add_argument("output", help="Destination .pt")
    p.add_argument("datasets", nargs="+")
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=28)
    p = subs.add_parser("export", help="Save just the trained CNN and independent pad vocabulary")
    p.add_argument("source")
    p.add_argument("output")
    p = subs.add_parser("audit", help="Check saved forward-only reports and end cards")
    p.add_argument("model")
    p.add_argument("folder")
    p.add_argument("datasets", nargs="*", help="Compare with the original training examples")
    for name in ("eval", "watch"):
        p = subs.add_parser(name, help="Run forward-only from BIOS")
        p.add_argument("model")
        p.add_argument("folder")
        p.add_argument("--decisions", type=int, help="Upper bound, defaults to the model horizon")
        p.add_argument("--gpu", action="store_true", help="Run visual inference on DirectML")
        p.add_argument(
            "--sample-seed",
            type=int,
            help="Sample among learned alternatives, incrementing the seed per trial",
        )
        p.add_argument(
            "--memory", action="store_true", help="Enable nonparametric visual retrieval"
        )
        if name == "watch":
            p.add_argument("--speed", type=float, default=1)
        else:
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
        train(args.datasets, args.output, args.epochs, args.threads, args.seed)
    elif args.action == "export":
        from .policy import export

        export(args.source, args.output)
    elif args.action == "audit":
        from .audit import audit

        audit(args.model, args.folder, args.datasets)
    elif args.action in ("eval", "watch", "play"):
        from .evaluate import evaluate

        if args.decisions is None:
            import torch

            model = torch.load(args.model, weights_only=True, map_location="cpu")
            args.decisions = model.get("horizon", model["examples"])
        if args.action == "play":
            if args.headless:
                args.speed = None
            args.folder = args.folder or datetime.now().strftime("runs/play-%Y%m%d-%H%M%S")
            args.memory = False
        if min(args.decisions, getattr(args, "runs", 1)) < 1:
            parser.error("Use positive run lengths")
        try:
            evaluate(
                args.model,
                args.folder,
                args.decisions,
                getattr(args, "runs", 1),
                memory=args.memory,
                speed=getattr(args, "speed", None),
                workers=getattr(args, "workers", 1),
                sample_seed=args.sample_seed,
                gpu=args.gpu,
            )
        except KeyboardInterrupt:
            if getattr(args, "speed", None) is None:
                raise
            print("Playback closed.")


if __name__ == "__main__":
    main()
