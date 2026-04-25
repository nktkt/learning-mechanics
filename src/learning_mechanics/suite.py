from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from learning_mechanics.experiments import ExperimentConfig, run_and_save
from learning_mechanics.modes import (
    LinearModeConfig,
    run_linear_mode_experiment,
    save_linear_mode_result,
    summarize_linear_modes,
)
from learning_mechanics.scaling import fit_power_law
from learning_mechanics.sweeps import (
    DeepLinearConfig,
    SweepResult,
    run_deep_linear_conservation_experiment,
    run_learning_rate_sweep,
    run_width_sweep,
    save_deep_linear_result,
    save_sweep,
)


@dataclass(frozen=True)
class SuiteConfig:
    steps: int = 120
    lr: float = 0.03
    batch_size: int = 64
    eval_interval: int = 40
    width: int = 64
    depth: int = 2
    activation: str = "tanh"
    seed: int = 0
    device: str = "cpu"
    hessian_samples: int = 48
    hessian_iterations: int = 6
    ntk_samples: int = 16
    widths: tuple[int, ...] = (16, 32, 64)
    lrs: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1)


@dataclass(frozen=True)
class SuiteResult:
    config: SuiteConfig
    summary: dict[str, Any]


def run_suite(config: SuiteConfig, out_dir: Path | str) -> SuiteResult:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    base_config = _base_experiment_config(config)

    demo_dir = output / "demo"
    demo = run_and_save(base_config, demo_dir)

    width_dir = output / "width-sweep"
    width_sweep = run_width_sweep(base_config, list(config.widths))
    save_sweep(width_sweep, width_dir, base_config)

    lr_dir = output / "lr-sweep"
    lr_sweep = run_learning_rate_sweep(base_config, list(config.lrs))
    save_sweep(lr_sweep, lr_dir, base_config)

    deep_dir = output / "deep-linear"
    deep_config = DeepLinearConfig(
        steps=config.steps,
        lr=config.lr,
        batch_size=max(config.batch_size, 1),
        eval_interval=config.eval_interval,
        seed=config.seed,
        device=config.device,
    )
    deep_result = run_deep_linear_conservation_experiment(deep_config)
    save_deep_linear_result(deep_result, deep_dir)

    modes_dir = output / "linear-modes"
    mode_config = LinearModeConfig(
        steps=config.steps,
        lr=config.lr,
        depth=max(config.depth + 1, 2),
        eval_interval=max(1, config.eval_interval // 4),
        device=config.device,
    )
    mode_result = run_linear_mode_experiment(mode_config)
    save_linear_mode_result(mode_result, modes_dir)
    mode_summary = summarize_linear_modes(mode_result)

    scaling = _fit_width_scaling(width_sweep)
    summary = _make_summary(
        config=config,
        demo_final=demo.metrics[-1],
        width_sweep=width_sweep,
        lr_sweep=lr_sweep,
        deep_final=deep_result.metrics[-1],
        mode_summary=mode_summary,
        scaling=scaling,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (output / "report.md").write_text(_render_report(summary) + "\n")
    return SuiteResult(config=config, summary=summary)


def _base_experiment_config(config: SuiteConfig) -> ExperimentConfig:
    return ExperimentConfig(
        steps=config.steps,
        lr=config.lr,
        batch_size=config.batch_size,
        eval_interval=config.eval_interval,
        width=config.width,
        depth=config.depth,
        activation=config.activation,
        seed=config.seed,
        device=config.device,
        hessian_samples=config.hessian_samples,
        hessian_iterations=config.hessian_iterations,
        ntk_samples=config.ntk_samples,
    )


def _fit_width_scaling(width_sweep: SweepResult) -> dict[str, float | str]:
    try:
        law = fit_power_law(
            [float(row["width"]) for row in width_sweep.rows],
            [float(row["test_loss"]) for row in width_sweep.rows],
        )
    except ValueError as error:
        return {"status": "failed", "error": str(error)}
    return {
        "status": "ok",
        "floor": law.floor,
        "amplitude": law.amplitude,
        "exponent": law.exponent,
        "r2": law.r2,
    }


def _make_summary(
    *,
    config: SuiteConfig,
    demo_final: dict[str, float | int],
    width_sweep: SweepResult,
    lr_sweep: SweepResult,
    deep_final: dict[str, float | int],
    mode_summary: dict[str, float | int],
    scaling: dict[str, float | str],
) -> dict[str, Any]:
    best_width = min(width_sweep.rows, key=lambda row: float(row["test_loss"]))
    best_lr = min(lr_sweep.rows, key=lambda row: float(row["test_loss"]))
    highest_edge = max(lr_sweep.rows, key=lambda row: float(row["max_edge_of_stability"]))
    return {
        "config": asdict(config),
        "demo": {
            "final_train_loss": float(demo_final["train_loss"]),
            "final_test_loss": float(demo_final["test_loss"]),
            "final_edge_of_stability": float(demo_final["edge_of_stability"]),
            "final_ntk_alignment_to_init": float(demo_final["ntk_alignment_to_init"]),
        },
        "width_sweep": {
            "rows": width_sweep.rows,
            "best_width": best_width,
        },
        "lr_sweep": {
            "rows": lr_sweep.rows,
            "best_lr": best_lr,
            "highest_edge": highest_edge,
        },
        "deep_linear": {
            "final_train_loss": float(deep_final["train_loss"]),
            "final_test_loss": float(deep_final["test_loss"]),
            "final_conservation_drift": float(deep_final["conservation_drift"]),
        },
        "linear_modes": mode_summary,
        "width_scaling_law": scaling,
    }


def _render_report(summary: dict[str, Any]) -> str:
    demo = summary["demo"]
    deep = summary["deep_linear"]
    width = summary["width_sweep"]
    lr = summary["lr_sweep"]
    modes = summary["linear_modes"]
    scaling = summary["width_scaling_law"]
    lines = [
        "# Learning Mechanics Suite Report",
        "",
        "## Training Dynamics",
        "",
        f"- final train loss: {_fmt(demo['final_train_loss'])}",
        f"- final test loss: {_fmt(demo['final_test_loss'])}",
        f"- final eta * lambda_max: {_fmt(demo['final_edge_of_stability'])}",
        f"- final NTK alignment to init: {_fmt(demo['final_ntk_alignment_to_init'])}",
        "",
        "## Width Sweep",
        "",
        "| width | test loss | eta * lambda_max | NTK drift | parameter drift | lazy/rich score |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in width["rows"]:
        lines.append(
            "| "
            f"{row['width']} | {_fmt(row['test_loss'])} | {_fmt(row['edge_of_stability'])} | "
            f"{_fmt(row['ntk_drift'])} | {_fmt(row['relative_parameter_displacement'])} | "
            f"{_fmt(row['lazy_rich_score'])} |"
        )
    lines.extend(
        [
            "",
            f"Best width by test loss: `{width['best_width']['width']}`.",
            "",
            "## Learning-Rate Sweep",
            "",
            "| lr | test loss | max eta * lambda_max | stable |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in lr["rows"]:
        lines.append(
            "| "
            f"{row['lr']} | {_fmt(row['test_loss'])} | {_fmt(row['max_edge_of_stability'])} | "
            f"{row['stable']} |"
        )
    lines.extend(
        [
            "",
            f"Best learning rate by test loss: `{lr['best_lr']['lr']}`.",
            f"Highest observed edge statistic: `{_fmt(lr['highest_edge']['max_edge_of_stability'])}`.",
            "",
            "## Deep-Linear Conservation",
            "",
            f"- final train loss: {_fmt(deep['final_train_loss'])}",
            f"- final test loss: {_fmt(deep['final_test_loss'])}",
            f"- final conservation drift: {_fmt(deep['final_conservation_drift'])}",
            "",
            "## Analytic Linear Modes",
            "",
            f"- final max theory error: {_fmt(modes['final_max_abs_error'])}",
            f"- final mean theory error: {_fmt(modes['final_mean_abs_error'])}",
            f"- worst mode: `{modes['worst_mode']}`",
            "",
            "## Width Scaling Fit",
            "",
        ]
    )
    if scaling["status"] == "ok":
        lines.extend(
            [
                "Fit form: `loss = floor + amplitude * width ** (-exponent)`.",
                f"- floor: {_fmt(scaling['floor'])}",
                f"- amplitude: {_fmt(scaling['amplitude'])}",
                f"- exponent: {_fmt(scaling['exponent'])}",
                f"- r2: {_fmt(scaling['r2'])}",
            ]
        )
    else:
        lines.append(f"Scaling fit failed: `{scaling['error']}`.")
    return "\n".join(lines)


def _fmt(value: float | int | str) -> str:
    if isinstance(value, str):
        return value
    number = float(value)
    if abs(number) >= 1000 or (0 < abs(number) < 0.001):
        return f"{number:.4e}"
    return f"{number:.6g}"
