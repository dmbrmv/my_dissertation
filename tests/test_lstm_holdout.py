import numpy as np
import pytest

from src.analytics.lstm_holdout import held_out_correlations, snow_errors


def test_cell_selection_uses_fit_only_and_retains_sign():
    fit = np.array([[-0.8, 0.8], [np.nan, 0.9]])
    test = np.array([[0.3, 0.99], [1.0, np.nan]])
    selected, check = held_out_correlations(fit, test)
    np.testing.assert_allclose(selected, [-0.8, 0.9])
    np.testing.assert_allclose(check, [0.3, np.nan])
    with pytest.raises(ValueError, match="No finite"):
        held_out_correlations(np.full_like(fit, np.nan), test)


def test_snow_errors_clip_in_physical_units_before_averaging_days():
    pred = np.array([[[-3.0], [1.0]], [[0.0], [2.0]]])
    ref_z = np.array([[[-1.0], [0.0]], [[0.0], [0.0]]])
    ref_cm = np.array([[[0.0], [2.0]], [[3.0], [3.0]]])
    mean = np.array([[2.0], [3.0]])
    sd = np.array([[2.0], [1.0]])
    mse, rmse = snow_errors(pred, ref_z, ref_cm, mean, sd)
    np.testing.assert_allclose(mse, [[0.5], [2.0]])
    np.testing.assert_allclose(rmse, np.sqrt([[2.0], [2.0]]))
    with pytest.raises(ValueError, match="positive"):
        snow_errors(pred, ref_z, ref_cm, mean, sd * 0)
