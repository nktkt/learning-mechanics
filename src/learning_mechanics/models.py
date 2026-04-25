from __future__ import annotations

import math

import torch
from torch import nn


def make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "gelu":
        return nn.GELU()
    if name == "linear":
        return nn.Identity()
    raise ValueError(f"unknown activation: {name}")


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        *,
        width: int = 64,
        depth: int = 2,
        activation: str = "tanh",
        bias: bool = True,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        dims = [input_dim, *([width] * depth), output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1], bias=bias) for i in range(len(dims) - 1)
        )
        self.activation_name = activation
        self.activation = make_activation(activation)
        self.reset_parameters(init_scale=init_scale)

    def reset_parameters(self, *, init_scale: float = 1.0) -> None:
        for index, layer in enumerate(self.layers):
            if index == len(self.layers) - 1:
                nn.init.xavier_normal_(layer.weight)
            elif self.activation_name == "relu":
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            else:
                nn.init.xavier_normal_(layer.weight)
            layer.weight.data.mul_(init_scale)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)

    @property
    def first_layer_weight(self) -> torch.Tensor:
        return self.layers[0].weight


class DeepLinear(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 16,
        depth: int = 3,
        init_scale: float = 0.3,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        dims = [input_dim, *([hidden_dim] * max(depth - 1, 0)), output_dim]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1], bias=bias) for i in range(len(dims) - 1)
        )
        self.reset_parameters(init_scale=init_scale)

    def reset_parameters(self, *, init_scale: float = 0.3) -> None:
        for layer in self.layers:
            fan_in = layer.weight.shape[1]
            nn.init.normal_(layer.weight, std=init_scale / math.sqrt(fan_in))
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def layer_weights(self) -> list[torch.Tensor]:
        return [layer.weight for layer in self.layers]
