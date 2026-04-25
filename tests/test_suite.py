from learning_mechanics.suite import SuiteConfig, run_suite


def test_suite_writes_summary_and_report(tmp_path):
    config = SuiteConfig(
        steps=1,
        eval_interval=1,
        width=6,
        widths=(4, 6),
        lrs=(0.01, 0.02),
        batch_size=4,
        hessian_samples=4,
        hessian_iterations=1,
        ntk_samples=3,
        seed=4,
    )

    result = run_suite(config, tmp_path)

    assert result.summary["width_sweep"]["best_width"]["width"] in {4, 6}
    assert result.summary["lr_sweep"]["best_lr"]["lr"] in {0.01, 0.02}
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "demo" / "metrics.csv").exists()
    assert (tmp_path / "width-sweep" / "width_sweep.csv").exists()
    assert (tmp_path / "lr-sweep" / "lr_sweep.csv").exists()
    assert (tmp_path / "deep-linear" / "metrics.csv").exists()
    assert (tmp_path / "linear-modes" / "metrics.csv").exists()
    assert "linear_modes" in result.summary
