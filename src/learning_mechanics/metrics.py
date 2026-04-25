from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn


def mse(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.mse_loss(model(x), y)


def flatten_parameters(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])


def relative_parameter_displacement(model: nn.Module, initial: torch.Tensor) -> float:
    current = flatten_parameters(model).to(initial.device)
    numerator = torch.linalg.vector_norm(current - initial)
    denominator = torch.linalg.vector_norm(initial).clamp_min(1e-12)
    return float((numerator / denominator).detach().cpu())


def gradient_norm(model: nn.Module, loss: torch.Tensor) -> float:
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    pieces = [g.detach().flatten() for g in grads if g is not None]
    if not pieces:
        return 0.0
    return float(torch.linalg.vector_norm(torch.cat(pieces)).cpu())


def top_hessian_eigenvalue(
    model: nn.Module,
    loss_closure: Callable[[], torch.Tensor],
    *,
    iterations: int = 12,
    seed: int = 0,
) -> float:
    """Estimate the dominant Hessian eigenvalue with Hessian-vector products."""

    params = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in params)
    generator = torch.Generator(device=params[0].device).manual_seed(seed)
    vector = torch.randn(total, generator=generator, device=params[0].device)
    vector = vector / torch.linalg.vector_norm(vector).clamp_min(1e-12)
    eigenvalue = torch.tensor(0.0, device=params[0].device)

    for _ in range(iterations):
        loss = loss_closure()
        grads = torch.autograd.grad(loss, params, create_graph=True)
        flat_grad = torch.cat([g.reshape(-1) for g in grads])
        grad_vector_dot = torch.dot(flat_grad, vector)
        hvp = torch.autograd.grad(grad_vector_dot, params)
        flat_hvp = torch.cat([h.detach().reshape(-1) for h in hvp])
        norm = torch.linalg.vector_norm(flat_hvp)
        if float(norm.cpu()) < 1e-12:
            return 0.0
        vector = flat_hvp / norm
        eigenvalue = torch.dot(vector, flat_hvp)

    return float(eigenvalue.detach().cpu())


def empirical_ntk(model: nn.Module, x: torch.Tensor, *, max_samples: int = 32) -> torch.Tensor:
    """Return the scalar-output empirical NTK K = J J^T on a small batch."""

    params = [p for p in model.parameters() if p.requires_grad]
    rows = []
    for sample in x[:max_samples]:
        model.zero_grad(set_to_none=True)
        output = model(sample.unsqueeze(0)).sum()
        grads = torch.autograd.grad(output, params, retain_graph=False)
        rows.append(torch.cat([g.detach().reshape(-1) for g in grads]))
    jacobian = torch.stack(rows, dim=0)
    return jacobian @ jacobian.T


def center_kernel(kernel: torch.Tensor) -> torch.Tensor:
    row_mean = kernel.mean(dim=1, keepdim=True)
    col_mean = kernel.mean(dim=0, keepdim=True)
    return kernel - row_mean - col_mean + kernel.mean()


def centered_kernel_alignment(a: torch.Tensor, b: torch.Tensor) -> float:
    centered_a = center_kernel(a.detach())
    centered_b = center_kernel(b.detach())
    numerator = torch.sum(centered_a * centered_b)
    denominator = (
        torch.linalg.matrix_norm(centered_a) * torch.linalg.matrix_norm(centered_b)
    ).clamp_min(1e-12)
    return float((numerator / denominator).clamp(-1.0, 1.0).cpu())


def feature_ansatz_alignment(
    model: nn.Module,
    x: torch.Tensor,
    *,
    max_samples: int = 64,
) -> dict[str, float]:
    """Compare first-layer Gram structure with average input-gradient covariance."""

    if not hasattr(model, "first_layer_weight"):
        return {"feature_frobenius_alignment": float("nan"), "feature_top_eigen_alignment": float("nan")}

    batch = x[:max_samples].detach().clone().requires_grad_(True)
    output = model(batch).sum()
    input_grads = torch.autograd.grad(output, batch, retain_graph=False)[0].detach()
    gradient_covariance = input_grads.T @ input_grads / max(1, input_grads.shape[0])

    first_weight = model.first_layer_weight.detach()
    weight_gram = first_weight.T @ first_weight / max(1, first_weight.shape[0])

    frobenius = _frobenius_cosine(weight_gram, gradient_covariance)
    top = _top_eigenvector_alignment(weight_gram, gradient_covariance)
    return {
        "feature_frobenius_alignment": frobenius,
        "feature_top_eigen_alignment": top,
    }


def _frobenius_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    numerator = torch.sum(a * b)
    denominator = (torch.linalg.matrix_norm(a) * torch.linalg.matrix_norm(b)).clamp_min(1e-12)
    return float((numerator / denominator).clamp(-1.0, 1.0).cpu())


def _top_eigenvector_alignment(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape[0] == 1:
        return 1.0
    _, a_vectors = torch.linalg.eigh((a + a.T) / 2)
    _, b_vectors = torch.linalg.eigh((b + b.T) / 2)
    a_top = a_vectors[:, -1]
    b_top = b_vectors[:, -1]
    return float(torch.abs(torch.dot(a_top, b_top)).clamp(0.0, 1.0).cpu())


def deep_linear_invariants(layer_weights: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Compute W_{i+1}^T W_{i+1} - W_i W_i^T for compatible adjacent layers."""

    invariants: list[torch.Tensor] = []
    for left, right in zip(layer_weights[:-1], layer_weights[1:]):
        if left.shape[0] != right.shape[1]:
            continue
        invariants.append(right.detach().T @ right.detach() - left.detach() @ left.detach().T)
    return invariants


def conservation_drift(
    baseline: Sequence[torch.Tensor],
    current: Sequence[torch.Tensor],
) -> float:
    if len(baseline) != len(current):
        raise ValueError("baseline and current must have the same number of invariants")
    if not baseline:
        return float("nan")
    relative_drifts = []
    for start, now in zip(baseline, current):
        numerator = torch.linalg.matrix_norm(now - start)
        denominator = torch.linalg.matrix_norm(start).clamp_min(1e-12)
        relative_drifts.append(numerator / denominator)
    return float(torch.stack(relative_drifts).max().cpu())
