"""Command-line entry point: python -m shoplearn."""

import argparse
import json
import sys

from lab08_core import ShopParams, compare_strategies
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, new_training, train_days


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # Keep invalid input to one short message, without a traceback or usage dump.
        raise ValueError(message)


def integer_at_least(minimum):
    def convert(text):
        try:
            value = int(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("must be an integer") from exc
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}")
        return value
    return convert


def make_parser():
    parser = Parser(prog="python -m shoplearn", description="Learn an inventory policy and resume it later.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train for new days and save a checkpoint")
    train.add_argument("--fee", type=integer_at_least(0), required=True)
    train.add_argument("--days", type=integer_at_least(1), required=True)
    train.add_argument("--seed", type=integer_at_least(0), required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    # None distinguishes an omitted setting from an explicitly supplied default.
    train.add_argument("--alpha", type=float)
    train.add_argument("--half-life", type=float)
    train.add_argument("--epsilon", type=float)

    evaluate = commands.add_parser("evaluate", help="read the saved policy's evaluation")
    evaluate.add_argument("file")

    compare = commands.add_parser("compare", help="compare the three Lab 07 routes")
    compare.add_argument("--fee", type=integer_at_least(0), required=True)
    compare.add_argument("--days", type=integer_at_least(1), required=True)
    compare.add_argument("--n-seeds", type=integer_at_least(2), required=True)
    return parser


def train_command(args):
    if args.resume:
        training, _ = load_checkpoint(args.resume)
        for name in ("fee", "seed", "alpha", "half_life", "epsilon"):
            requested = getattr(args, name)
            if requested is not None and requested != getattr(training.settings, name):
                option = name.replace("_", "-")
                raise ValueError(f"--{option} does not match the checkpoint")
    else:
        settings = Settings(
            args.fee, args.seed,
            0.5 if args.alpha is None else args.alpha,
            50.0 if args.half_life is None else args.half_life,
            0.2 if args.epsilon is None else args.epsilon,
        )
        training = new_training(settings)
    train_days(training, args.days)
    evaluation = save_checkpoint(args.out, training)
    return {
        "checkpoint": args.out,
        "days_trained": training.days_trained,
        "q_sha256": evaluation["q_sha256"],
    }


def compare_command(args):
    comparison = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)),
    )
    # Wall-clock timings vary and are not required by the command's contract.
    keys = ("route", "runs", "regret_mean", "score_sd")
    return {
        "fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
        "optimum": comparison.optimum,
        "routes": [{key: row[key] for key in keys} for row in comparison.rows()],
    }


def main(argv=None):
    try:
        args = make_parser().parse_args(argv)
        if args.command == "train":
            result = train_command(args)
        elif args.command == "evaluate":
            _, result = load_checkpoint(args.file)
        else:
            result = compare_command(args)
        print(json.dumps(result, allow_nan=False))
        return 0
    except (ValueError, OSError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
