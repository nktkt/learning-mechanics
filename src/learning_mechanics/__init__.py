"""Learning-mechanics experiments and diagnostics."""

from learning_mechanics.experiments import ExperimentConfig, ExperimentResult
from learning_mechanics.modes import LinearModeConfig, LinearModeResult
from learning_mechanics.scaling import ScalingLaw, fit_power_law
from learning_mechanics.suite import SuiteConfig, SuiteResult
from learning_mechanics.sweeps import DeepLinearConfig, SweepResult

__all__ = [
    "DeepLinearConfig",
    "ExperimentConfig",
    "ExperimentResult",
    "LinearModeConfig",
    "LinearModeResult",
    "ScalingLaw",
    "SuiteConfig",
    "SuiteResult",
    "SweepResult",
    "fit_power_law",
]
