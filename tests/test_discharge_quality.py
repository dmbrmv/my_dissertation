"""Regression cases for observation screening, independent of any model archive."""

import numpy as np
import pandas as pd
import pytest

from src.timeseries_stats.discharge_quality import (
    DATES,
    FLAGS,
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
    # A cold season no longer vetoes a weak response to substantial melt.
    df.loc["2019-01-01":"2019-06-30", "t"] = -1
    r = assess_gauge("a", df).set_index("year")
    assert r.at[2018, "lag_snow"] == 19
    assert not r.at[2018, "snow"]
    assert r.at[2019, "snow"] and r.at[2019, "grade"] == "C"
    assert r.at[2019, "n_ref"] == 12
    assert r.at[2019, "med_w"] == pytest.approx(r.at[2019, "w"])


def test_six_signs_and_negative_observations():
    assert set(FLAGS) == {"negative", "constant", "linear", "spike", "snow", "rain"}
    df = series()
    df.loc["2015-09-10", ["cms", "q"]] = [-2, -0.2]
    r = assess_gauge("a", df).set_index("year")
    assert r.at[2015, "negative"] and r.at[2015, "grade"] == "C"
    assert r.at[2015, "n_negative"] == 1
    assert not r.at[2015, "rain_checked"] and not r.at[2015, "snow_checked"]
    assert r.at[2015, "n_ref"] == 12
    assert r.drop(2015).n_ref.eq(11).all()


def test_no_rain_response_requires_zero_hits_and_usual_response():
    df = series()
    day = DATES.dayofyear.to_numpy()
    df["swe"] = 0.0
    df["t"] = 5.0
    storms = np.isin(day, [20, 70, 120, 170, 220, 270, 320])
    df["p"] = np.where(storms, 15, 1)
    df["cms"] = 10 + 0.1 * np.sin(day / 4)
    # Other years usually respond after two days. In 2019 only one storm responds.
    hit = storms & ((DATES.year < 2019) | ((DATES.year == 2019) & (day == 70)))
    df.loc[np.roll(hit, 2), "cms"] += 4
    df["q"] = df.cms / 10
    r = assess_gauge("a", df).set_index("year")
    assert r.at[2020, "lag_rain"] == 2 and r.at[2020, "n_rain"] == 7
    assert r.at[2020, "rain"] and r.at[2020, "grade"] == "C"
    assert r.at[2019, "hits"] == 1 and not r.at[2019, "rain"]
    df["cms"] = 10 + 0.1 * np.sin(day / 4)
    df["q"] = df.cms / 10
    r = assess_gauge("a", df).set_index("year")
    assert not r.rain.any()


def test_repeated_plateaus_count_as_one_kind_and_isolated_spike_as_one_more():
    df = series()
    df.loc["2014-06-10":"2014-06-20", "cms"] = 4
    df.loc["2014-09-10":"2014-09-20", "cms"] = 3
    df.loc["2015-05-01":"2015-07-01", "p"] = 0
    df.loc["2015-06-04", "cms"] = 200
    df["q"] = df.cms / 10
    r = assess_gauge("a", df).set_index("year")
    assert r.at[2014, "n_constant"] == 2 and r.at[2014, "grade"] == "B"
    assert r.at[2015, "spike"] and r.at[2015, "grade"] == "B"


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
    q[220:241] = np.arange(21)
    assert _pattern(q) == ([(200, 210)], [(220, 240)])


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
    assert r.at[2012, "n_ref"] == 8 and r.at[2012, "grade"] in "ABC"
    assert r.loc[:2011, "grade"].isna().all()
    assert r.at[2017, "n_ref"] == 8 and r.at[2017, "grade"] in "ABC"
    assert r.at[2020, "q_gaps"] == 0 and r.loc[2017:, "n_obs"].sum() == 1460
    df.loc[:"2015-12-31", ["cms", "q"]] = np.nan
    short = assess_gauge("a", df).set_index("year")
    assert short.at[2016, "n_ref"] == 4 and short.at[2016, "status"] == "ref"
    assert short.grade.isna().all()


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
