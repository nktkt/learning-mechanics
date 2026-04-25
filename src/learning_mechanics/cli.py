from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from learning_mechanics.experiments import ExperimentConfig, run_and_save
from learning_mechanics.modes import LinearModeConfig, run_linear_mode_experiment, save_linear_mode_result
from learning_mechanics.scaling import batch_scaling_recipe, fit_power_law
from learning_mechanics.suite import SuiteConfig, run_suite
from learning_mechanics.sweeps import (
    DeepLinearConfig,
    run_deep_linear_conservation_experiment,
    run_learning_rate_sweep,
    run_width_sweep,
    save_deep_linear_result,
    save_sweep,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="learning-mechanics")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="run a toy learning-mechanics experiment")
    demo.add_argument("--out", type=Path, default=Path("runs/demo"))
    demo.add_argument("--steps", type=int, default=200)
    demo.add_argument("--lr", type=float, default=0.03)
    demo.add_argument("--batch-size", type=int, default=64)
    demo.add_argument("--eval-interval", type=int, default=20)
    demo.add_argument("--width", type=int, default=64)
    demo.add_argument("--depth", type=int, default=2)
    demo.add_argument("--activation", choices=["tanh", "relu", "gelu", "linear"], default="tanh")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--device", default="cpu")

    width_sweep = subparsers.add_parser("width-sweep", help="compare lazy/rich diagnostics across widths")
    _add_shared_experiment_args(width_sweep)
    width_sweep.add_argument("--widths", default="8,16,32,64")
    width_sweep.add_argument("--out", type=Path, default=Path("runs/width-sweep"))

    lr_sweep = subparsers.add_parser("lr-sweep", help="compare edge-of-stability diagnostics across learning rates")
    _add_shared_experiment_args(lr_sweep)
    lr_sweep.add_argument("--lrs", default="0.003,0.01,0.03,0.1")
    lr_sweep.add_argument("--out", type=Path, default=Path("runs/lr-sweep"))

    deep_linear = subparsers.add_parser("deep-linear", help="run a deep-linear conservation-law experiment")
    deep_linear.add_argument("--out", type=Path, default=Path("runs/deep-linear"))
    deep_linear.add_argument("--steps", type=int, default=200)
    deep_linear.add_argument("--lr", type=float, default=0.03)
    deep_linear.add_argument("--batch-size", type=int, default=128)
    deep_linear.add_argument("--eval-interval", type=int, default=20)
    deep_linear.add_argument("--input-dim", type=int, default=16)
    deep_linear.add_argument("--hidden-dim", type=int, default=16)
    deep_linear.add_argument("--output-dim", type=int, default=4)
    deep_linear.add_argument("--rank", type=int, default=3)
    deep_linear.add_argument("--depth", type=int, default=4)
    deep_linear.add_argument("--seed", type=int, default=0)
    deep_linear.add_argument("--device", default="cpu")

    linear_modes = subparsers.add_parser("linear-modes", help="compare analytic and PyTorch deep-linear mode dynamics")
    linear_modes.add_argument("--out", type=Path, default=Path("runs/linear-modes"))
    linear_modes.add_argument("--steps", type=int, default=200)
    linear_modes.add_argument("--lr", type=float, default=0.03)
    linear_modes.add_argument("--depth", type=int, default=3)
    linear_modes.add_argument("--init", type=float, default=0.35)
    linear_modes.add_argument("--singular-values", default="3.0,1.0,0.3")
    linear_modes.add_argument("--eval-interval", type=int, default=5)
    linear_modes.add_argument("--device", default="cpu")

    suite = subparsers.add_parser("suite", help="run the recommended paper-style experiment suite")
    _add_shared_experiment_args(suite)
    suite.add_argument("--widths", default="16,32,64")
    suite.add_argument("--lrs", default="0.003,0.01,0.03,0.1")
    suite.add_argument("--out", type=Path, default=Path("runs/paper-suite"))

    scaling = subparsers.add_parser("fit-scaling", help="fit y = c + a * x^-b")
    scaling.add_argument("--x", required=True, help="comma-separated positive x values")
    scaling.add_argument("--y", required=True, help="comma-separated y values")
    scaling.add_argument("--floor", type=float, default=None)

    batch = subparsers.add_parser("batch-scale", help="transfer learning rate to a new batch size")
    batch.add_argument("--optimizer", required=True)
    batch.add_argument("--lr", type=float, required=True)
    batch.add_argument("--batch-size", type=int, required=True)
    batch.add_argument("--new-batch-size", type=int, required=True)
    batch.add_argument("--steps", type=int, default=None)

    args = parser.parse_args()

    if args.command == "demo":
        config = ExperimentConfig(
            steps=args.steps,
            lr=args.lr,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            width=args.width,
            depth=args.depth,
            activation=args.activation,
            seed=args.seed,
            device=args.device,
        )
        result = run_and_save(config, args.out)
        print(json.dumps({"out": str(args.out), "config": asdict(config), "snapshots": len(result.metrics)}, indent=2))
        return

    if args.command == "width-sweep":
        config = _config_from_shared_args(args)
        result = run_width_sweep(config, _parse_ints(args.widths))
        save_sweep(result, args.out, config)
        print(json.dumps({"out": str(args.out), "rows": len(result.rows), "kind": result.kind}, indent=2))
        return

    if args.command == "lr-sweep":
        config = _config_from_shared_args(args)
        result = run_learning_rate_sweep(config, _parse_floats(args.lrs))
        save_sweep(result, args.out, config)
        print(json.dumps({"out": str(args.out), "rows": len(result.rows), "kind": result.kind}, indent=2))
        return

    if args.command == "deep-linear":
        config = DeepLinearConfig(
            steps=args.steps,
            lr=args.lr,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=args.output_dim,
            rank=args.rank,
            depth=args.depth,
            seed=args.seed,
            device=args.device,
        )
        result = run_deep_linear_conservation_experiment(config)
        save_deep_linear_result(result, args.out)
        print(json.dumps({"out": str(args.out), "config": asdict(config), "snapshots": len(result.metrics)}, indent=2))
        return

    if args.command == "linear-modes":
        config = LinearModeConfig(
            steps=args.steps,
            lr=args.lr,
            depth=args.depth,
            init=args.init,
            singular_values=tuple(_parse_floats(args.singular_values)),
            eval_interval=args.eval_interval,
            device=args.device,
        )
        result = run_linear_mode_experiment(config)
        save_linear_mode_result(result, args.out)
        print(json.dumps({"out": str(args.out), "config": asdict(config), "rows": len(result.rows)}, indent=2))
        return

    if args.command == "suite":
        config = SuiteConfig(
            steps=args.steps,
            lr=args.lr,
            batch_size=args.batch_size,
            eval_interval=args.eval_interval,
            width=args.width,
            depth=args.depth,
            activation=args.activation,
            seed=args.seed,
            device=args.device,
            hessian_samples=args.hessian_samples,
            hessian_iterations=args.hessian_iterations,
            ntk_samples=args.ntk_samples,
            widths=tuple(_parse_ints(args.widths)),
            lrs=tuple(_parse_floats(args.lrs)),
        )
        result = run_suite(config, args.out)
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "report": str(args.out / "report.md"),
                    "summary": str(args.out / "summary.json"),
                    "best_width": result.summary["width_sweep"]["best_width"]["width"],
                    "best_lr": result.summary["lr_sweep"]["best_lr"]["lr"],
                },
                indent=2,
            )
        )
        return

    if args.command == "fit-scaling":
        law = fit_power_law(_parse_floats(args.x), _parse_floats(args.y), floor=args.floor)
        print(json.dumps(asdict(law), indent=2))
        return

    if args.command == "batch-scale":
        recipe = batch_scaling_recipe(
            optimizer=args.optimizer,
            lr=args.lr,
            batch_size=args.batch_size,
            new_batch_size=args.new_batch_size,
            steps=args.steps,
        )
        print(json.dumps(recipe, indent=2))
        return


def _parse_floats(text: str) -> list[float]:
    values = [piece.strip() for piece in text.split(",") if piece.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one number")
    return [float(value) for value in values]


def _parse_ints(text: str) -> list[int]:
    values = [piece.strip() for piece in text.split(",") if piece.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return [int(value) for value in values]


def _add_shared_experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-interval", type=int, default=40)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--activation", choices=["tanh", "relu", "gelu", "linear"], default="tanh")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hessian-samples", type=int, default=48)
    parser.add_argument("--hessian-iterations", type=int, default=6)
    parser.add_argument("--ntk-samples", type=int, default=16)


def _config_from_shared_args(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        width=args.width,
        depth=args.depth,
        activation=args.activation,
        seed=args.seed,
        device=args.device,
        hessian_samples=args.hessian_samples,
        hessian_iterations=args.hessian_iterations,
        ntk_samples=args.ntk_samples,
    )


if __name__ == "__main__":
    main()
