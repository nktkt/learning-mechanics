from learning_mechanics.modes import LinearModeConfig, run_linear_mode_experiment, summarize_linear_modes


def test_linear_mode_theory_matches_pytorch_sgd():
    config = LinearModeConfig(
        steps=5,
        lr=0.02,
        depth=3,
        init=0.4,
        singular_values=(2.0, 0.5),
        eval_interval=1,
    )

    result = run_linear_mode_experiment(config)
    summary = summarize_linear_modes(result)

    assert len(result.rows) == 12
    assert summary["final_step"] == 5
    assert summary["final_max_abs_error"] < 1e-12
