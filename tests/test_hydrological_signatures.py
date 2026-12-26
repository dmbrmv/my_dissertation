import numpy as np

from src.timeseries_stats.hydrological_signatures import calculate_signature_errors


def test_near_zero_signature_keeps_percent_and_absolute_units_separate():
    errors = calculate_signature_errors(
        obs_mean=2.0,
        sim_mean=2.2,
        obs_bfi=0.4,
        sim_bfi=0.5,
        obs_q5=8.0,
        sim_q5=10.0,
        obs_q95=0.005,
        sim_q95=0.1,
    )

    assert np.isclose(errors["mean_error_pct"], 10.0)
    assert np.isnan(errors["q95_error_pct"])
    assert np.isclose(errors["q95_abs_error"], 0.095)

    underestimated = calculate_signature_errors(
        obs_mean=2.0,
        sim_mean=1.8,
        obs_bfi=0.4,
        sim_bfi=0.3,
        obs_q5=8.0,
        sim_q5=6.0,
        obs_q95=0.005,
        sim_q95=0.0,
    )
    assert np.isclose(underestimated["mean_abs_error"], 0.2)
    assert np.isclose(underestimated["q95_abs_error"], 0.005)
