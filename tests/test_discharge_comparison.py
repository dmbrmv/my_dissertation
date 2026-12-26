import numpy as np
import pandas as pd
import pytest

from scripts.compare_discharge_quality import summarize


def test_match_year_before_counting_gauges():
    idx = pd.MultiIndex.from_product([["a", "b", "c"], ["2017", "2018"]], names=["gauge_id", "year"])
    annual = pd.DataFrame(
        {
            "status": ["C", "A", "C", "C", "C", "gap"],
            "HBV": [0.1, 0.1, -3, 0.2, 0.9, np.nan],
            "R17": [0.5, 0.2, 0.1, -0.5, 0.2, np.nan],
        },
        index=idx,
    )
    full = pd.DataFrame({"HBV": [0.3, 0.1, 0.9], "R17": [0.4, 0.2, 0.3]}, index=["a", "b", "c"])
    result = summarize(annual, full)
    assert result.same_year_low.tolist() == [False, True, False]
    assert result.years_c.tolist() == [1, 2, 1]
    assert result.graded_years.tolist() == [2, 2, 1]
    annual.loc[("a", "2017"), "HBV"] = np.nan
    with pytest.raises(ValueError, match="NSE"):
        summarize(annual, full)
