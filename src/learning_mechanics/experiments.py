from __future__ import annotations

import csv
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from learning_mechanics.data import make_teacher_student_regression
from learning_mechanics.metrics import (
    centered_kernel_alignment,
    empirical_ntk,
    feature_ansatz_alignment,
    flatten_parameters,
    gradient_norm,
    mse,
    relative_parameter_displacement,
    top_hessian_eigenvalue,
)
from learning_mechanics.models import MLP


@dataclass(frozen=True)
class ExperimentConfig:
    steps: int = 200
    lr: float = 0.03
    batch_size: int = 64
    eval_interval: int = 20
    train_size: int = 512
    test_size: int = 256
    input_dim: int = 16
    output_dim: int = 1
    teacher_width: int = 32
    width: int = 64
    depth: int = 2
    activation: str = "tanh"
    noise_std: float = 0.03
    momentum: float = 0.0
    seed: int = 0
    device: str = "cpu"
    hessian_samples: int = 64
    hessian_iterations: int = 10
    ntk_samples: int = 16


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    metrics: list[dict[str, float | int]]


def run_toy_mechanics_experiment(config: ExperimentConfig) -> ExperimentResult:
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    dataset = make_teacher_student_regression(
        n_train=config.train_size,
        n_test=config.test_size,
        input_dim=config.input_dim,
        teacher_width=config.teacher_width,
        output_dim=config.output_dim,
        noise_std=config.noise_std,
        activation=config.activation,
        seed=config.seed,
    ).to(device)

    model = MLP(
        config.input_dim,
        config.output_dim,
        width=config.width,
        depth=config.depth,
        activation=config.activation,
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=config.momentum)
    initial_parameters = flatten_parameters(model)
    ntk_x = dataset.x_train[: config.ntk_samples]
    initial_ntk = empirical_ntk(model, ntk_x, max_samples=config.ntk_samples)

    generator = torch.Generator(device=device).manual_seed(config.seed + 1)
    metrics: list[dict[str, float | int]] = []

    for step in range(config.steps + 1):
        if step % config.eval_interval == 0 or step == config.steps:
            metrics.append(_snapshot(config, model, dataset, initial_parameters, initial_ntk, step))

        if step == config.steps:
            break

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

    return ExperimentResult(config=config, metrics=metrics)


def _snapshot(
    config: ExperimentConfig,
    model: nn.Module,
    dataset: Any,
    initial_parameters: torch.Tensor,
    initial_ntk: torch.Tensor,
    step: int,
) -> dict[str, float | int]:
    hessian_x = dataset.x_train[: config.hessian_samples]
    hessian_y = dataset.y_train[: config.hessian_samples]

    def loss_closure() -> torch.Tensor:
        return mse(model, hessian_x, hessian_y)

    with torch.no_grad():
        train_loss = float(mse(model, dataset.x_train, dataset.y_train).cpu())
        test_loss = float(mse(model, dataset.x_test, dataset.y_test).cpu())

    eval_loss = loss_closure()
    grad = gradient_norm(model, eval_loss)
    lambda_max = top_hessian_eigenvalue(
        model,
        loss_closure,
        iterations=config.hessian_iterations,
        seed=config.seed + step,
    )
    ntk = empirical_ntk(model, dataset.x_train[: config.ntk_samples], max_samples=config.ntk_samples)
    feature_metrics = feature_ansatz_alignment(model, dataset.x_train, max_samples=config.hessian_samples)

    row: dict[str, float | int] = {
        "step": step,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "grad_norm": grad,
        "top_hessian_eigenvalue": lambda_max,
        "edge_of_stability": config.lr * lambda_max,
        "relative_parameter_displacement": relative_parameter_displacement(model, initial_parameters),
        "ntk_alignment_to_init": centered_kernel_alignment(initial_ntk, ntk),
    }
    row.update(feature_metrics)
    return row


def run_and_save(config: ExperimentConfig, out_dir: Path | str) -> ExperimentResult:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = run_toy_mechanics_experiment(config)

    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    write_jsonl(result.metrics, output / "metrics.jsonl")
    write_csv(result.metrics, output / "metrics.csv")
    plot_metrics(result.metrics, output / "metrics.png")
    return result


def write_jsonl(rows: list[dict[str, float | int]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(rows: list[dict[str, float | int]], path: Path) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_metrics(rows: list[dict[str, float | int]], path: Path) -> None:
    mpl_config = Path(tempfile.gettempdir()) / "learning-mechanics-matplotlib"
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config))
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if not rows:
        return
    steps = [row["step"] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)

    axes[0, 0].plot(steps, [row["train_loss"] for row in rows], label="train")
    axes[0, 0].plot(steps, [row["test_loss"] for row in rows], label="test")
    axes[0, 0].set_title("loss")
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend()

    axes[0, 1].plot(steps, [row["edge_of_stability"] for row in rows])
    axes[0, 1].axhline(2.0, color="black", linewidth=1, linestyle="--")
    axes[0, 1].set_title("eta * lambda_max")

    axes[1, 0].plot(steps, [row["relative_parameter_displacement"] for row in rows])
    axes[1, 0].set_title("parameter displacement")

    axes[1, 1].plot(steps, [row["ntk_alignment_to_init"] for row in rows], label="NTK")
    axes[1, 1].plot(
        steps,
        [row["feature_frobenius_alignment"] for row in rows],
        label="feature ansatz",
    )
    axes[1, 1].set_title("alignment")
    axes[1, 1].legend()

    for axis in axes.ravel():
        axis.set_xlabel("step")
        axis.grid(alpha=0.25)

    fig.savefig(path, dpi=160)
    plt.close(fig)
