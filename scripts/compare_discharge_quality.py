"""Compare annual A–C grades with archived MSWEP NSE by gauge.

Run after scripts.assess_discharge_quality from the project root:
    pixi run --frozen python -m scripts.compare_discharge_quality --output results/quality_mswep

Use the four main models together on the 991 gauges and the transfer LSTM
alone on the 303 gauges. Keep incomplete gauges in the exported tables,
but compare four-year NSE by C occurrence only for gauges graded each year.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

YEARS = ["2017", "2018", "2019", "2020"]


def summarize(annual, full):
    """Match C and simultaneous NSE below 0.5 in the same year, then count each gauge once."""
    models = list(full.columns)
    c = annual.status.eq("C")
    low = annual[models].lt(0.5).all(axis=1)
    graded = annual.status.isin(["A", "B", "C"])
    if not np.isfinite(annual.loc[graded, models]).all().all():
        raise ValueError("Missing or invalid NSE on a graded gauge-year")
    out = full.copy()
    out["graded_years"] = graded.groupby(level="gauge_id").sum()
    out["years_c"] = c.groupby(level="gauge_id").sum()
    out["same_year_low"] = (c & low).groupby(level="gauge_id").any()
    return out


def compare(grades, scores, size):
    """Join the published model configurations and check the number of paired days."""
    if size == 991:
        folder, layer, models = "main991", "raw", ["HBV", "GR4J", "RFR", "R17"]
    else:
        folder, layer, models = "all303_available_pairs", "plus", ["T"]
    rows = grades[(grades["sample"] == size) & grades.year.isin(YEARS)]
    annual = rows.set_index(["gauge_id", "year"], verify_integrity=True)[["status", "n_obs"]]
    if len(annual) != 4 * size or rows.gauge_id.nunique() != size:
        raise ValueError(f"Expected four records for each of {size} gauges")
    expected = annual.n_obs.groupby(level="gauge_id").sum()
    full = pd.DataFrame(index=expected.index)
    for model in models:
        path = scores / folder / f"{model}_mswep.parquet"
        values = pd.read_parquet(
            path, columns=["gauge_id", "period", "layer", "source", "NSE", "n_pairs"]
        )
        values = values[(values.layer == layer) & values.period.isin([*YEARS, "full"])]
        if len(values) != 5 * size or not values.source.eq("mswep").all():
            raise ValueError(f"Unexpected sample or forcing in {path}")
        test = values[values.period == "full"].set_index("gauge_id", verify_integrity=True)
        yearly = values[values.period != "full"].set_index(["gauge_id", "period"], verify_integrity=True)
        yearly.index.names = annual.index.names
        if not (
            test.n_pairs.reindex(expected.index).eq(expected).all()
            and yearly.n_pairs.reindex(annual.index).eq(annual.n_obs).all()
        ):
            raise ValueError(f"Observation coverage does not match the grades in {path}")
        full[model] = test.NSE
        annual[model] = yearly.NSE
    if not np.isfinite(full).all().all():
        raise ValueError("Invalid four-year NSE")
    return annual, summarize(annual, full)


def main():
    """Export annual values and one full-period row per gauge for each sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/derived/discharge_quality_six"))
    parser.add_argument("--scores", type=Path, default=Path("data/derived/common_test_2017_2020"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grades = pd.read_csv(args.input / "annual.csv", dtype={"gauge_id": str, "year": str})
    results = {size: compare(grades, args.scores, size) for size in (991, 303)}
    args.output.mkdir(parents=True, exist_ok=False)
    for size, (annual, gauges) in results.items():
        annual.to_csv(args.output / f"annual_{size}.csv")
        gauges.to_csv(args.output / f"gauges_{size}.csv")
        valid = gauges[gauges.graded_years == 4]
        groups = valid.groupby(valid.years_c.gt(0).rename("any_c"))
        print(size, "gauges compared:", len(valid), "C with low NSE:", valid.same_year_low.sum())
        print(groups.size().rename("gauges").to_frame().join(groups[list(annual.columns[2:])].median()))


if __name__ == "__main__":
    main()
