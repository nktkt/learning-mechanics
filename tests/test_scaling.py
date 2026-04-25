import numpy as np

from learning_mechanics.scaling import batch_scaling_recipe, fit_power_law


def test_fit_power_law_recovers_known_exponent_with_fixed_floor():
    x = np.array([10.0, 30.0, 100.0, 300.0, 1000.0])
    y = 0.2 + 3.0 * x**-0.6

    law = fit_power_law(x, y, floor=0.2)

    assert abs(law.floor - 0.2) < 1e-12
    assert abs(law.amplitude - 3.0) < 1e-10
    assert abs(law.exponent - 0.6) < 1e-10
    assert law.r2 > 0.999999


def test_batch_scaling_recipe_uses_expected_rules():
    sgd = batch_scaling_recipe(optimizer="sgd", lr=0.1, batch_size=128, new_batch_size=512, steps=1000)
    adam = batch_scaling_recipe(optimizer="adamw", lr=0.001, batch_size=128, new_batch_size=512)

    assert sgd["new_lr"] == 0.4
    assert sgd["new_steps_same_examples"] == 250
    assert adam["new_lr"] == 0.002
