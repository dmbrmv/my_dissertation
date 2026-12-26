"""Out-of-sample checks for the regional MSWEP LSTM in Chapter 3."""

import numpy as np


def held_out_correlations(fit: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select by absolute fit correlation per gauge and return both signed correlations.

    The last axis lists cells in ascending order. Ties go to the first cell.
    A missing test correlation must never trigger selection of another cell.
    """
    if fit.ndim != 2 or fit.shape != test.shape:
        raise ValueError("Expected matching gauge-by-cell matrices")
    if not np.isfinite(fit).any(axis=1).all():
        raise ValueError("No finite fit correlation for at least one gauge")
    cell = np.where(np.isfinite(fit), np.abs(fit), -1).argmax(axis=1)
    row = np.arange(len(cell))
    return fit[row, cell], test[row, cell]


def snow_errors(
    prediction_z: np.ndarray,
    reference_z: np.ndarray,
    reference_cm: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return gauge-wise MSE in standardised units and RMSE in cm for each snow variable.

    Daily arrays have axes (gauge, day, variable). The reference means and
    standard deviations have axes (gauge, variable) and come from 2009–2016.
    """
    if (
        prediction_z.ndim != 3
        or prediction_z.shape != reference_z.shape
        or reference_z.shape != reference_cm.shape
    ):
        raise ValueError("Expected matching daily arrays")
    if mean.shape != prediction_z.shape[::2] or sd.shape != mean.shape or (sd <= 0).any():
        raise ValueError("Expected one mean and positive standard deviation per gauge and variable")
    if not all(np.isfinite(a).all() for a in (prediction_z, reference_z, reference_cm, mean, sd)):
        raise ValueError("Incomplete snow data")
    mean, sd = mean[:, None, :], sd[:, None, :]
    prediction_cm = np.maximum(prediction_z * sd + mean, 0)
    clipped_z = np.maximum(prediction_z, -mean / sd)
    mse = np.mean((clipped_z - reference_z) ** 2, axis=1)
    rmse_cm = np.sqrt(np.mean((prediction_cm - reference_cm) ** 2, axis=1))
    return mse, rmse_cm
