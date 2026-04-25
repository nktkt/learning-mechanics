from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from learning_mechanics.experiments import write_csv, write_jsonl


@dataclass(frozen=True)
class LinearModeConfig:
    steps: int = 200
    lr: float = 0.03
    depth: int = 3
    init: float = 0.35
    singular_values: tuple[float, ...] = (3.0, 1.0, 0.3)
    eval_interval: int = 5
    device: str = "cpu"


@dataclass(frozen=True)
class LinearModeResult:
    config: LinearModeConfig
    rows: list[dict[str, float | int]]


class DiagonalDeepLinear(nn.Module):
    """Deep-linear network restricted to teacher-aligned singular directions."""

    def __init__(self, *, depth: int, modes: int, init: float, device: torch.device) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if init == 0:
            raise ValueError("init must be nonzero")
        self.layers = nn.ParameterList(
            [nn.Parameter(torch.full((modes,), init, dtype=torch.float64, device=device)) for _ in range(depth)]
        )

    def products(self) -> torch.Tensor:
        return torch.stack(list(self.layers), dim=0).prod(dim=0)


def run_linear_mode_experiment(config: LinearModeConfig) -> LinearModeResult:
    device = torch.device(config.device)
    targets = torch.tensor(config.singular_values, dtype=torch.float64, device=device)
    model = DiagonalDeepLinear(
        depth=config.depth,
        modes=len(config.singular_values),
        init=config.init,
        device=device,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr)
    theory_layers = torch.full(
        (config.depth, len(config.singular_values)),
        config.init,
        dtype=torch.float64,
        device=device,
    )
    rows: list[dict[str, float | int]] = []

    for step in range(config.steps + 1):
        if step % config.eval_interval == 0 or step == config.steps:
            rows.extend(_mode_rows(step, targets, model.products().detach(), theory_layers.prod(dim=0)))

        if step == config.steps:
            break

        optimizer.zero_grad(set_to_none=True)
        loss = 0.5 * torch.sum((model.products() - targets) ** 2)
        loss.backward()
        optimizer.step()
        theory_layers = _analytic_sgd_step(theory_layers, targets, config.lr)

    return LinearModeResult(config=config, rows=rows)


def save_linear_mode_result(result: LinearModeResult, out_dir: Path | str) -> None:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(result.config), indent=2) + "\n")
    write_jsonl(result.rows, output / "metrics.jsonl")
    write_csv(result.rows, output / "metrics.csv")
    plot_linear_modes(result.rows, output / "metrics.png")


def summarize_linear_modes(result: LinearModeResult) -> dict[str, float | int]:
    final_step = max(int(row["step"]) for row in result.rows)
    final_rows = [row for row in result.rows if int(row["step"]) == final_step]
    best_row = min(final_rows, key=lambda row: float(row["abs_error"]))
    worst_row = max(final_rows, key=lambda row: float(row["abs_error"]))
    return {
        "final_step": final_step,
        "final_max_abs_error": float(worst_row["abs_error"]),
        "final_mean_abs_error": sum(float(row["abs_error"]) for row in final_rows) / len(final_rows),
        "best_mode": int(best_row["mode"]),
        "worst_mode": int(worst_row["mode"]),
    }


def _analytic_sgd_step(layers: torch.Tensor, targets: torch.Tensor, lr: float) -> torch.Tensor:
    products = layers.prod(dim=0)
    gradients = (products - targets).unsqueeze(0) * products.unsqueeze(0) / layers
    return layers - lr * gradients


def _mode_rows(
    step: int,
    targets: torch.Tensor,
    measured: torch.Tensor,
    predicted: torch.Tensor,
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for mode in range(targets.numel()):
        error = measured[mode] - predicted[mode]
        target = targets[mode].abs().clamp_min(1e-12)
        rows.append(
            {
                "step": step,
                "mode": mode,
                "target_singular_value": float(targets[mode].detach().cpu()),
                "measured_singular_value": float(measured[mode].detach().cpu()),
                "predicted_singular_value": float(predicted[mode].detach().cpu()),
                "abs_error": float(error.abs().detach().cpu()),
                "relative_error": float((error.abs() / target).detach().cpu()),
            }
        )
    return rows


def plot_linear_modes(rows: list[dict[str, float | int]], path: Path) -> None:
    if not rows:
        return
    mpl_config = Path(tempfile.gettempdir()) / "learning-mechanics-matplotlib"
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config))
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    modes = sorted({int(row["mode"]) for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for mode in modes:
        mode_rows = [row for row in rows if int(row["mode"]) == mode]
        steps = [row["step"] for row in mode_rows]
        axes[0].plot(steps, [row["measured_singular_value"] for row in mode_rows], marker="o", label=f"mode {mode}")
        axes[0].plot(steps, [row["predicted_singular_value"] for row in mode_rows], linestyle="--")
        axes[1].plot(
            steps,
            [max(float(row["abs_error"]), 1e-18) for row in mode_rows],
            marker="o",
            label=f"mode {mode}",
        )

    axes[0].set_title("singular-mode learning")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("student singular value")
    axes[0].legend()
    axes[1].set_title("theory vs PyTorch error")
    axes[1].set_xlabel("step")
    axes[1].set_yscale("log")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)
