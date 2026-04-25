from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScalingLaw:
    floor: float
    amplitude: float
    exponent: float
    r2: float

    def predict(self, x: np.ndarray | float) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        return self.floor + self.amplitude * np.power(values, -self.exponent)


def fit_power_law(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    *,
    floor: float | None = None,
    floor_grid_size: int = 200,
) -> ScalingLaw:
    """Fit y = floor + amplitude * x ** (-exponent)."""

    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    if x_array.ndim != 1 or y_array.ndim != 1 or x_array.shape != y_array.shape:
        raise ValueError("x and y must be one-dimensional arrays with the same shape")
    if len(x_array) < 2:
        raise ValueError("at least two observations are required")
    if np.any(x_array <= 0):
        raise ValueError("x values must be positive")

    candidate_floors = [float(floor)] if floor is not None else _candidate_floors(y_array, floor_grid_size)
    best: ScalingLaw | None = None
    best_sse = float("inf")

    for candidate in candidate_floors:
        shifted = y_array - candidate
        if np.any(shifted <= 0):
            continue
        slope, intercept = np.polyfit(np.log(x_array), np.log(shifted), deg=1)
        amplitude = float(np.exp(intercept))
        exponent = float(-slope)
        prediction = candidate + amplitude * np.power(x_array, -exponent)
        residual = y_array - prediction
        sse = float(np.sum(residual**2))
        total = float(np.sum((y_array - y_array.mean()) ** 2))
        r2 = 1.0 if total <= 1e-20 else 1.0 - sse / total
        law = ScalingLaw(
            floor=float(candidate),
            amplitude=amplitude,
            exponent=exponent,
            r2=float(r2),
        )
        if sse < best_sse:
            best = law
            best_sse = sse

    if best is None:
        raise ValueError("could not fit a positive shifted power law")
    return best


def _candidate_floors(y: np.ndarray, grid_size: int) -> list[float]:
    minimum = float(np.min(y))
    spread = float(np.max(y) - minimum)
    lower = min(0.0, minimum - 0.25 * max(spread, abs(minimum), 1e-8))
    upper = minimum - 1e-9
    if grid_size <= 1:
        return [lower]
    return np.linspace(lower, upper, grid_size).tolist()


def scale_sgd_learning_rate(lr: float, batch_size: int, new_batch_size: int) -> float:
    """Linear scaling rule for SGD-like optimizers."""

    return lr * new_batch_size / batch_size


def scale_adam_learning_rate(lr: float, batch_size: int, new_batch_size: int) -> float:
    """Square-root batch scaling often used as an Adam-family heuristic."""

    return lr * (new_batch_size / batch_size) ** 0.5


def batch_scaling_recipe(
    *,
    optimizer: str,
    lr: float,
    batch_size: int,
    new_batch_size: int,
    steps: int | None = None,
) -> dict[str, float | int | str]:
    if batch_size <= 0 or new_batch_size <= 0:
        raise ValueError("batch sizes must be positive")
    name = optimizer.lower()
    if name in {"sgd", "momentum", "nesterov"}:
        new_lr = scale_sgd_learning_rate(lr, batch_size, new_batch_size)
        rule = "linear"
    elif name in {"adam", "adamw", "rmsprop"}:
        new_lr = scale_adam_learning_rate(lr, batch_size, new_batch_size)
        rule = "sqrt"
    else:
        raise ValueError(f"unsupported optimizer: {optimizer}")

    output: dict[str, float | int | str] = {
        "optimizer": name,
        "rule": rule,
        "old_lr": lr,
        "new_lr": new_lr,
        "old_batch_size": batch_size,
        "new_batch_size": new_batch_size,
    }
    if steps is not None:
        output["old_steps"] = steps
        output["new_steps_same_examples"] = max(1, round(steps * batch_size / new_batch_size))
    return output
