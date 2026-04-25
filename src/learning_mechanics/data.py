from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RegressionDataset:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor

    def to(self, device: torch.device | str) -> "RegressionDataset":
        return RegressionDataset(
            x_train=self.x_train.to(device),
            y_train=self.y_train.to(device),
            x_test=self.x_test.to(device),
            y_test=self.y_test.to(device),
        )


def _activation(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "relu":
        return torch.relu(x)
    if name == "tanh":
        return torch.tanh(x)
    if name == "gelu":
        return torch.nn.functional.gelu(x)
    if name == "linear":
        return x
    raise ValueError(f"unknown activation: {name}")


def make_teacher_student_regression(
    *,
    n_train: int = 512,
    n_test: int = 256,
    input_dim: int = 16,
    teacher_width: int = 32,
    output_dim: int = 1,
    noise_std: float = 0.03,
    activation: str = "tanh",
    seed: int = 0,
    normalize_targets: bool = True,
) -> RegressionDataset:
    """Create a deterministic teacher-student regression task."""

    generator = torch.Generator().manual_seed(seed)
    w1 = torch.randn(teacher_width, input_dim, generator=generator) / input_dim**0.5
    b1 = 0.2 * torch.randn(teacher_width, generator=generator)
    w2 = torch.randn(output_dim, teacher_width, generator=generator) / teacher_width**0.5

    def sample(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(n, input_dim, generator=generator)
        hidden = _activation(activation, x @ w1.T + b1)
        y = hidden @ w2.T
        if noise_std:
            y = y + noise_std * torch.randn(y.shape, generator=generator)
        return x, y

    x_train, y_train = sample(n_train)
    x_test, y_test = sample(n_test)

    if normalize_targets:
        mean = y_train.mean(dim=0, keepdim=True)
        std = y_train.std(dim=0, keepdim=True).clamp_min(1e-8)
        y_train = (y_train - mean) / std
        y_test = (y_test - mean) / std

    return RegressionDataset(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)


def make_low_rank_linear_regression(
    *,
    n_train: int = 512,
    n_test: int = 256,
    input_dim: int = 20,
    output_dim: int = 4,
    rank: int = 3,
    noise_std: float = 0.02,
    seed: int = 0,
) -> RegressionDataset:
    """A solvable linear task useful for deep-linear conservation experiments."""

    generator = torch.Generator().manual_seed(seed)
    left = torch.randn(output_dim, rank, generator=generator) / rank**0.5
    right = torch.randn(rank, input_dim, generator=generator) / input_dim**0.5
    teacher = left @ right

    def sample(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(n, input_dim, generator=generator)
        y = x @ teacher.T
        if noise_std:
            y = y + noise_std * torch.randn(y.shape, generator=generator)
        return x, y

    x_train, y_train = sample(n_train)
    x_test, y_test = sample(n_test)
    return RegressionDataset(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
