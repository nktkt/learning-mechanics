from learning_mechanics.experiments import ExperimentConfig, run_toy_mechanics_experiment
from learning_mechanics.sweeps import (
    DeepLinearConfig,
    run_deep_linear_conservation_experiment,
    run_learning_rate_sweep,
    run_width_sweep,
)


def test_toy_experiment_produces_metrics():
    config = ExperimentConfig(
        steps=2,
        eval_interval=1,
        train_size=24,
        test_size=12,
        input_dim=4,
        teacher_width=6,
        width=8,
        depth=1,
        batch_size=8,
        hessian_samples=8,
        hessian_iterations=2,
        ntk_samples=4,
        seed=1,
    )

    result = run_toy_mechanics_experiment(config)

    assert len(result.metrics) == 3
    assert result.metrics[0]["step"] == 0
    assert "edge_of_stability" in result.metrics[-1]
    assert "ntk_alignment_to_init" in result.metrics[-1]


def test_width_and_lr_sweeps_summarize_runs():
    config = ExperimentConfig(
        steps=1,
        eval_interval=1,
        train_size=16,
        test_size=8,
        input_dim=3,
        teacher_width=5,
        width=6,
        depth=1,
        batch_size=4,
        hessian_samples=4,
        hessian_iterations=1,
        ntk_samples=3,
        seed=2,
    )

    width_result = run_width_sweep(config, [4, 6])
    lr_result = run_learning_rate_sweep(config, [0.01, 0.02])

    assert [row["width"] for row in width_result.rows] == [4, 6]
    assert [row["lr"] for row in lr_result.rows] == [0.01, 0.02]
    assert "lazy_rich_score" in width_result.rows[0]
    assert "max_edge_of_stability" in lr_result.rows[0]


def test_deep_linear_conservation_experiment_records_drift():
    config = DeepLinearConfig(
        steps=2,
        eval_interval=1,
        train_size=18,
        test_size=8,
        input_dim=4,
        hidden_dim=5,
        output_dim=2,
        rank=2,
        depth=3,
        batch_size=6,
        seed=3,
    )

    result = run_deep_linear_conservation_experiment(config)

    assert len(result.metrics) == 3
    assert result.metrics[0]["conservation_drift"] == 0.0
    assert result.metrics[-1]["conservation_drift"] >= 0.0
