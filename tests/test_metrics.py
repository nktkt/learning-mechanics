import torch

from learning_mechanics.metrics import (
    centered_kernel_alignment,
    conservation_drift,
    deep_linear_invariants,
    feature_ansatz_alignment,
)
from learning_mechanics.models import DeepLinear, MLP


def test_centered_kernel_alignment_self_is_one():
    kernel = torch.tensor([[2.0, 0.5], [0.5, 1.0]])

    assert centered_kernel_alignment(kernel, kernel) > 0.999999


def test_feature_ansatz_alignment_is_bounded():
    model = MLP(4, 1, width=8, depth=1)
    x = torch.randn(10, 4)

    values = feature_ansatz_alignment(model, x)

    assert -1.0 <= values["feature_frobenius_alignment"] <= 1.0
    assert 0.0 <= values["feature_top_eigen_alignment"] <= 1.0


def test_deep_linear_conservation_drift_zero_for_same_state():
    model = DeepLinear(3, 2, hidden_dim=5, depth=3)
    invariants = deep_linear_invariants(model.layer_weights())

    assert conservation_drift(invariants, invariants) == 0.0
