from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from learning_mechanics.data import make_low_rank_linear_regression
from learning_mechanics.experiments import ExperimentConfig, run_toy_mechanics_experiment, write_csv, write_jsonl
from learning_mechanics.metrics import conservation_drift, deep_linear_invariants, mse
from learning_mechanics.models import DeepLinear


@dataclass(frozen=True)
class SweepResult:
    kind: str
    rows: list[dict[str, float | int | str]]


@dataclass(frozen=True)
class DeepLinearConfig:
    steps: int = 200
    lr: float = 0.03
    batch_size: int = 128
    eval_interval: int = 20
    train_size: int = 512
    test_size: int = 256
    input_dim: int = 16
    hidden_dim: int = 16
    output_dim: int = 4
    rank: int = 3
    depth: int = 4
    noise_std: float = 0.02
    seed: int = 0
    device: str = "cpu"


@dataclass(frozen=True)
class DeepLinearResult:
    config: DeepLinearConfig
    metrics: list[dict[str, float | int]]


def run_width_sweep(base_config: ExperimentConfig, widths: list[int]) -> SweepResult:
    rows: list[dict[str, float | int | str]] = []
    for width in widths:
        result = run_toy_mechanics_experiment(replace(base_config, width=width))
        final = result.metrics[-1]
        rows.append(_summarize_run(final, "width", width))
    return SweepResult(kind="width", rows=rows)


def run_learning_rate_sweep(base_config: ExperimentConfig, lrs: list[float]) -> SweepResult:
    rows: list[dict[str, float | int | str]] = []
    for lr in lrs:
        result = run_toy_mechanics_experiment(replace(base_config, lr=lr))
        final = result.metrics[-1]
        max_edge = max(row["edge_of_stability"] for row in result.metrics)
        rows.append(
            {
                **_summarize_run(final, "lr", lr),
                "max_edge_of_stability": float(max_edge),
                "stable": int(_is_stable_run(result.metrics)),
            }
        )
    return SweepResult(kind="lr", rows=rows)


def save_sweep(result: SweepResult, out_dir: Path | str, config: ExperimentConfig) -> None:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    write_jsonl(result.rows, output / f"{result.kind}_sweep.jsonl")
    write_csv(result.rows, output / f"{result.kind}_sweep.csv")
    plot_sweep(result, output / f"{result.kind}_sweep.png")


def run_deep_linear_conservation_experiment(config: DeepLinearConfig) -> DeepLinearResult:
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    dataset = make_low_rank_linear_regression(
        n_train=config.train_size,
        n_test=config.test_size,
        input_dim=config.input_dim,
        output_dim=config.output_dim,
        rank=config.rank,
        noise_std=config.noise_std,
        seed=config.seed,
    ).to(device)
    model = DeepLinear(
        config.input_dim,
        config.output_dim,
        hidden_dim=config.hidden_dim,
        depth=config.depth,
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr)
    baseline = deep_linear_invariants(model.layer_weights())
    generator = torch.Generator(device=device).manual_seed(config.seed + 17)
    metrics: list[dict[str, float | int]] = []

    for step in range(config.steps + 1):
        if step % config.eval_interval == 0 or step == config.steps:
            current = deep_linear_invariants(model.layer_weights())
            with torch.no_grad():
                train_loss = float(mse(model, dataset.x_train, dataset.y_train).cpu())
                test_loss = float(mse(model, dataset.x_test, dataset.y_test).cpu())
            metrics.append(
                {
                    "step": step,
                    "train_loss": train_loss,
                    "test_loss": test_loss,
                    "conservation_drift": conservation_drift(baseline, current),
                }
            )

        if step == config.steps:
            break

        if config.batch_size >= dataset.x_train.shape[0]:
            x_batch = dataset.x_train
            y_batch = dataset.y_train
        else:
            indices = torch.randint(
                high=dataset.x_train.shape[0],
                size=(config.batch_size,),
                generator=generator,
                device=device,
            )
            x_batch = dataset.x_train[indices]
            y_batch = dataset.y_train[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = mse(model, x_batch, y_batch)
        loss.backward()
        optimizer.step()

    return DeepLinearResult(config=config, metrics=metrics)


def save_deep_linear_result(result: DeepLinearResult, out_dir: Path | str) -> None:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(result.config), indent=2) + "\n")
    write_jsonl(result.metrics, output / "metrics.jsonl")
    write_csv(result.metrics, output / "metrics.csv")
    plot_deep_linear(result.metrics, output / "metrics.png")


def _summarize_run(
    final: dict[str, float | int],
    variable_name: str,
    variable_value: float | int,
) -> dict[str, float | int | str]:
    ntk_alignment = float(final["ntk_alignment_to_init"])
    displacement = float(final["relative_parameter_displacement"])
    return {
        variable_name: variable_value,
        "train_loss": float(final["train_loss"]),
        "test_loss": float(final["test_loss"]),
        "edge_of_stability": float(final["edge_of_stability"]),
        "relative_parameter_displacement": displacement,
        "ntk_alignment_to_init": ntk_alignment,
        "ntk_drift": 1.0 - ntk_alignment,
        "feature_frobenius_alignment": float(final["feature_frobenius_alignment"]),
        "lazy_rich_score": displacement * (1.0 - ntk_alignment),
    }


def _is_stable_run(rows: list[dict[str, float | int]]) -> bool:
    for row in rows:
        train_loss = float(row["train_loss"])
        test_loss = float(row["test_loss"])
        if not torch.isfinite(torch.tensor([train_loss, test_loss])).all():
            return False
        if train_loss > 1e6 or test_loss > 1e6:
            return False
    return True


def _prepare_matplotlib() -> None:
    mpl_config = Path(tempfile.gettempdir()) / "learning-mechanics-matplotlib"
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config))
    import matplotlib

    matplotlib.use("Agg", force=True)


def plot_sweep(result: SweepResult, path: Path) -> None:
    if not result.rows:
        return
    _prepare_matplotlib()
    import matplotlib.pyplot as plt

    x_key = result.kind
    x = [row[x_key] for row in result.rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)

    axes[0].plot(x, [row["test_loss"] for row in result.rows], marker="o")
    axes[0].set_title("test loss")
    axes[0].set_yscale("log")

    axes[1].plot(x, [row["edge_of_stability"] for row in result.rows], marker="o")
    axes[1].axhline(2.0, color="black", linewidth=1, linestyle="--")
    axes[1].set_title("eta * lambda_max")

    axes[2].plot(x, [row["ntk_drift"] for row in result.rows], marker="o", label="NTK drift")
    axes[2].plot(
        x,
        [row["relative_parameter_displacement"] for row in result.rows],
        marker="o",
        label="parameter drift",
    )
    axes[2].set_title("lazy/rich diagnostics")
    axes[2].legend()

    for axis in axes:
        axis.set_xlabel(x_key)
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_deep_linear(rows: list[dict[str, float | int]], path: Path) -> None:
    if not rows:
        return
    _prepare_matplotlib()
    import matplotlib.pyplot as plt

    steps = [row["step"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), constrained_layout=True)
    axes[0].plot(steps, [row["train_loss"] for row in rows], label="train")
    axes[0].plot(steps, [row["test_loss"] for row in rows], label="test")
    axes[0].set_yscale("log")
    axes[0].set_title("loss")
    axes[0].legend()
    axes[1].plot(steps, [row["conservation_drift"] for row in rows])
    axes[1].set_title("conservation drift")
    for axis in axes:
        axis.set_xlabel("step")
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)
