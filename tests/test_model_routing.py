"""Routing checks that require neither gauge data nor model calibration."""

import numpy as np
import pandas as pd
import pytest

from src.models.gr4j import model as gr4j
from src.models.hbv import hbv


def test_gr4j_retains_both_unit_hydrographs_for_long_lags(monkeypatch):
    def check_mass(compute):
        def checked(x4, nh):
            weights = compute(x4, nh)
            assert weights.sum() == pytest.approx(1.0)
            return weights

        return checked

    for name in ("_compute_uh1", "_compute_uh2"):
        monkeypatch.setattr(gr4j, name, check_mass(getattr(gr4j, name)))
    rain = pd.DataFrame({"prcp": [1.0], "pet_mm_day": [0.0]})
    gr4j.simulation(rain, [300, 0, 100, 24.5])
    for invalid in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="x4"):
            gr4j.simulation(rain, [300, 0, 100, invalid])


def test_hbv_default_and_triangular_routing():
    pulse = np.r_[1.0, np.zeros(9)]
    default = hbv._apply_routing(pulse, 3)
    np.testing.assert_array_equal(default, hbv._apply_routing(pulse, 3, routing="legacy_butterworth"))
    triangular = hbv._apply_routing(pulse, 2.5, routing="triangular")
    np.testing.assert_allclose(triangular, [0.32, 0.60, 0.08, *([0.0] * 7)])
    with pytest.raises(ValueError, match="routing"):
        hbv._apply_routing(pulse, 3, routing="unknown")
