"""Reproduce the two calendar-year A–C tables without fitting a model.

From the project root on the dissertation data disk run:

    pixi run --frozen python -m scripts.assess_discharge_quality \
        --output data/derived/discharge_quality_six

Use --data for another phd_data directory and --land-mask for an ERA5-Land
0.1° GRIB covering the basins. Only the valid-cell bitmap is read from GRIB.
The neural input manifests identify gauging stations and verify the source
NetCDFs. Precipitation comes solely from the archived MSWEP input series.

annual.csv reports six flags. A single shape issue (constant, linear, spike)
gives B. Two distinct shape issues, negative flow, missing rain response
or weak snowmelt response give C. A means no issue detected by available
checks. A blank grade means missing observations (gap) or fewer than five
other complete, nonnegative years at the gauge in 2008–2020 (ref).
period.csv gives the mode of the available grades and the number of
observed days in the 1,460-day model test.
"""

import argparse
import hashlib
from pathlib import Path

import eccodes
import geopandas as gpd
from netCDF4 import Dataset, num2date
import numpy as np
import pandas as pd

from src.timeseries_stats.discharge_quality import DATES, assess_gauge, period_grades

MASK_RELATIVE = Path(
    "Hydrology/regions/russia/MeteoData/DownloadedHourly/InitialEra5Land/"
    "total_precipitation/era5_land_totalprecipitation_2024_01_days_1.grib"
)


def _land_mask(path):
    with path.open("rb") as stream:
        msg = eccodes.codes_grib_new_from_file(stream)
        if msg is None:
            raise ValueError(f"No GRIB message in {path}")
        try:

            def key(name):
                return eccodes.codes_get(msg, name)

            if (
                key("gridType") != "regular_ll"
                or not key("bitmapPresent")
                or key("scanningMode") != 0
                or key("iDirectionIncrementInDegrees") != 0.1
                or key("jDirectionIncrementInDegrees") != 0.1
            ):
                raise ValueError("Expected north-to-south 0.1° ERA5-Land grid with a bitmap")
            north = round(key("latitudeOfFirstGridPointInDegrees") * 10)
            west = round(key("longitudeOfFirstGridPointInDegrees") * 10)
            cells = eccodes.codes_get_array(msg, "bitmap").reshape(key("Nj"), key("Ni"))
            return cells.astype(bool), north, west
        finally:
            eccodes.codes_release(msg)


def _effective_weight(weights_path, geom, mask):
    # Reconstruct the grid origin used to write the dissertation's unlabelled weights.
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda part: part.area)
    cells, north, west = mask
    left, bottom, right, top = [round(round(v / 0.05) * 0.05, 2) for v in geom.bounds]
    x = int(np.ceil(left * 10 - 1e-8)) - west
    y = north - int(np.floor(top * 10 + 1e-8))
    x_end = int(np.floor(right * 10 + 1e-8)) - west + 1
    y_end = north - int(np.ceil(bottom * 10 - 1e-8)) + 1
    if y < 0 or x < 0 or y_end > cells.shape[0] or x_end > cells.shape[1]:
        raise ValueError(f"Mask does not cover {weights_path}")
    valid = cells[y:y_end, x:x_end]
    with Dataset(weights_path) as ds:
        weights = ds["weights"][:].filled(0)
    if weights.shape != valid.shape or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError(f"Invalid grid or weights in {weights_path}")
    effective = weights[valid].sum()
    if not effective > 0:
        raise ValueError(f"No valid cells in {weights_path}")
    return effective


def _daily(path, expected, snow_root, effective):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Input differs from model manifest: {path}")
    with Dataset("daily.nc", memory=raw) as ds:
        time = ds["date" if "date" in ds.variables else "index"]
        if (
            len(time) != len(DATES)
            or not np.all(np.diff(time[:]) == 1)
            or not time.units.startswith("days since ")
            or str(num2date(time[0], time.units))[:10] != "2008-01-01"
            or str(np.asarray(ds["gauge_id"][:]).item()) != path.stem
        ):
            raise ValueError(f"Unexpected dates or gauge in {path}")

        def daily(key):
            return ds[key][:].filled(np.nan).ravel()

        frame = pd.DataFrame(
            {
                "cms": daily("q_cms_s"),
                "q": daily("q_mm_day"),
                "p": daily("prcp_mswep"),
                "t": (daily("t_max_e5l") + daily("t_min_e5l")) * 0.5,
            },
            index=DATES,
        )
    snow = snow_root / "era5_land/snow_depth_water_equivalent" / f"{path.stem}.csv"
    series = pd.read_csv(snow, index_col="date", parse_dates=["date"]).swe_e5l.reindex(DATES)
    # Archived SWE is the sum of 24 hourly weighted depths in cm.
    frame["swe"] = (series * (10 / (24 * effective))).clip(lower=0)
    return frame


def assess_network(data: Path, land_mask: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the frozen 991 and 303 lists separately, keeping all station IDs."""
    mask = _land_mask(land_mask)
    snow_root = data / "meteo_grids_2024/snow_and_subsurface"
    geo = gpd.read_file(data / "geometry/russia_cis_ws.gpkg", columns=["gauge_id"]).set_index("gauge_id")
    geo.index = geo.index.astype(str)
    if geo.crs.to_epsg() != 4326:
        raise ValueError("Watershed coordinates must be longitude and latitude in EPSG:4326")
    all_years = []
    used = set()
    for size, folder in [(991, "nc_all_q"), (303, "ws_related_meteo/nc_concat")]:
        manifest = data / f"derived/common_test_2017_2020/neural/inputs{size}.csv"
        gauges = pd.read_csv(manifest, dtype={"gauge_id": str}, usecols=["gauge_id", "sha"])
        ids = set(gauges.gauge_id)
        if (
            len(gauges) != size
            or len(ids) != size
            or ids & used
            or not gauges.gauge_id.str.isdigit().all()
        ):
            raise ValueError(f"Invalid or overlapping gauge list in {manifest}")
        used.update(ids)
        for rec in gauges.itertuples():
            g = rec.gauge_id
            effective = _effective_weight(
                snow_root / f"weights/0.05/{g}.nc", geo.at[g, "geometry"], mask
            )
            daily = _daily(data / folder / f"{g}.nc", rec.sha, snow_root, effective)
            annual = assess_gauge(g, daily)
            annual["sample"] = size
            all_years.append(annual)
    annual = pd.concat(all_years, ignore_index=True)
    summary = period_grades(annual)
    coverage = (
        annual[annual.year >= 2017]
        .groupby("gauge_id")
        .agg(sample=("sample", "first"), test_observations=("n_obs", "sum"), test_gaps=("q_gaps", "sum"))
    )
    return annual, summary.join(coverage, on="gauge_id")


def main():
    """Write a new result directory without overwriting an earlier run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--land-mask", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    mask = args.land_mask or args.data.resolve().parent / MASK_RELATIVE
    annual, summary = assess_network(args.data, mask)
    args.output.mkdir(parents=True, exist_ok=False)
    annual.to_csv(args.output / "annual.csv", index=False)
    summary.to_csv(args.output / "period.csv", index=False)
    print(pd.crosstab([annual["sample"], annual.year], annual.status))


if __name__ == "__main__":
    main()
