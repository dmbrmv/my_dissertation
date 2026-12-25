"""Regression cases for observation screening, independent of any model archive."""

import numpy as np
import pandas as pd
import pytest

from src.timeseries_stats.discharge_quality import (
    DATES,
    _corr_profile,
    _pattern,
    _rain_events,
    _spike_days,
    assess_gauge,
    grade,
    period_grades,
)


def series():
    # Keep a natural-looking seasonal rise and a non-linear daily recession.
    day = DATES.dayofyear.to_numpy()
    q = 6 + np.sin(day / 13) + 35 * np.exp(-(((day - 108) / 10) ** 2))
    return pd.DataFrame(
        {
            "cms": q,
            "q": q / 10,
            "p": np.where(day % 5 == 0, 3.0, 0.0),
            "t": np.where(day < 90, -4.0, 4.0),
            "swe": np.clip(105 - day, 0, 20) * 5.0,
        },
        index=DATES,
    )


@pytest.mark.parametrize(
    ("ordinary", "critical", "expected"), [(0, 0, "A"), (1, 0, "B"), (2, 0, "C"), (0, 1, "C")]
)
def test_distinct_flag_counts(ordinary, critical, expected):
    assert grade(ordinary, critical) == expected


def test_suppressed_melt_and_delayed_melt():
    df = series()
    # Other years peak 19 days after crossing the end-of-melt threshold.
    day = DATES.dayofyear.to_numpy()
    q = 6 + np.sin(day / 13) + 35 * np.exp(-(((day - 122) / 10) ** 2))
    df["cms"] = q
    df["q"] = q / 10
    df.loc["2019-01-01":"2019-06-30", ["cms", "q"]] *= 0.01
    r = assess_gauge("a", df).set_index("year")
    assert r.at[2018, "lag_snow"] == 19
    assert not r.at[2018, "snow_failure"]
    assert r.at[2019, "snow_failure"] and r.at[2019, "grade"] == "C"


def test_meteorological_lag_and_event_window():
    p = np.zeros(80)
    p[[10, 11, 45]] = [4, 8, 7]
    q = 5 + np.roll(p, 5)
    clear = np.ones(80, dtype=bool)
    assert np.nanargmax(_corr_profile(q, p, clear)) == 5
    assert _rain_events(q, p, clear, 3, 5) == [True, True]
    # The weaker rain on day 10 still raises Q on day 15, within four days of day 11.
    assert _rain_events(q, p, clear, 3, 4) == [True, False]
    clear[44] = False
    assert _rain_events(q, p, clear, 3, 5) == [True]


def test_constant_and_linear_spells_including_winter_exception():
    q = np.full(len(DATES), np.nan)
    q[:11] = 1
    q[200:211] = 3
    q[220:231] = np.arange(11)
    assert _pattern(q) == ([(200, 210)], [(220, 230)])


def test_dry_isolated_spike_requires_a_meteorological_check():
    q = np.ones(70)
    q[40] = 4
    p = np.zeros_like(q)
    swe = np.zeros_like(q)
    assert _spike_days(q, p, swe) == [40]
    p[26] = 1
    assert not _spike_days(q, p, swe)
    p[:] = 0
    swe[:26] = 1
    assert not _spike_days(q, p, swe)


def test_missing_observations_and_short_history_are_not_grade_a():
    df = series()
    df.loc[:"2011-12-31", ["cms", "q"]] = np.nan
    df.loc["2020-12-31", ["cms", "q", "p"]] = np.nan
    r = assess_gauge("a", df).set_index("year")
    assert r.at[2008, "status"] == "gap" and r.at[2008, "q_gaps"] == 366
    assert r.at[2012, "n_ref"] == 4 and r.at[2012, "status"] == "ref"
    assert r.loc[:2016, "grade"].isna().all()
    assert r.at[2017, "n_ref"] == 5 and r.at[2017, "grade"] in "ABC"
    assert r.at[2020, "q_gaps"] == 0 and r.loc[2017:, "n_obs"].sum() == 1460


def test_period_grade_uses_worse_tie_and_excludes_ungraded_years():
    rows = pd.DataFrame(
        [("a", 2017, None), ("a", 2018, "A"), ("a", 2019, "C"), ("b", 2019, None)],
        columns=["gauge_id", "year", "grade"],
    )
    result = period_grades(rows).set_index("gauge_id")
    assert result.at["a", "grade"] == "C" and pd.isna(result.at["b", "grade"])
    with pytest.raises(ValueError):
        period_grades(pd.concat([rows, rows]))


def test_missing_or_misaligned_inputs_fail_loudly():
    df = series()
    with pytest.raises(ValueError, match="dates"):
        assess_gauge("a", df.iloc[1:])
    df.loc["2019-05-01", "swe"] = np.nan
    with pytest.raises(ValueError, match="forcing"):
        assess_gauge("a", df)
