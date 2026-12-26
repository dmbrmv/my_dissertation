"""Display annual and modal discharge grades on the dissertation's NSE grids.

    pixi run --frozen python -m scripts.plot_discharge_quality \
        --data data --input data/derived/discharge_quality_six --output figures/discharge_quality_six

The colour shows the most severe available grade in a cell. Missing-data statuses
appear only where no gauge is graded. Bars count gauges, not hexagons.
"""

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.plots.hex_maps import hexes_plots_n

COLORS = {"A": "#45AD81", "B": "#FFCE54", "C": "#D94542", "gap": "#ffffff", "ref": "#74B6EA"}
LABELS = {"gap": "Пропуски", "ref": "Мало\nопорных лет"}
PRIORITY = {"ref": -2, "gap": -1, "A": 0, "B": 1, "C": 2}


def read_classes(folder: Path) -> pd.DataFrame:
    """Check station membership, all 13 years and the worse-class tie break."""
    annual = pd.read_csv(
        folder / "annual.csv", dtype={"gauge_id": str}, usecols=["gauge_id", "year", "sample", "status"]
    )
    period = pd.read_csv(folder / "period.csv", dtype={"gauge_id": str}).set_index(
        "gauge_id", verify_integrity=True
    )
    if period["sample"].value_counts().to_dict() != {991: 991, 303: 303} or len(period) != 1294:
        raise ValueError("Expected 991 main and 303 transfer gauges")
    if not annual["sample"].eq(annual.gauge_id.map(period["sample"])).all():
        raise ValueError("Annual and period gauge lists disagree")
    years = annual.pivot(index="gauge_id", columns="year", values="status")
    if (
        list(years) != list(range(2008, 2021))
        or len(years) != len(period)
        or not years.isin(list(COLORS)).all().all()
    ):
        raise ValueError("Expected one A, B, C, gap or ref observation per gauge-year in 2008–2020")
    counts = pd.DataFrame({c: years.eq(c).sum(axis=1) for c in "CBA"})
    mode = counts.idxmax(axis=1).where(counts.sum(axis=1) > 0, "ref")
    if not mode.eq(period.grade.reindex(mode.index).fillna("ref")).all():
        raise ValueError("Period grades do not match annual grades")
    return years.join(period["sample"]).assign(period=mode)


def legend(fig, left, bottom, width, height, counts, palette, single, limit):
    """Align the frequency bars with the categorical colour key."""
    n = len(counts)
    x = left + width * 0.089
    bottom += (0.157 if single else 0.074) / height
    w = width * 0.848
    ax = fig.add_axes([x, bottom + 0.216 / height, w, 0.375 / height])
    ax.bar(
        np.arange(n),
        list(counts.values()),
        width=0.995,
        color=palette(np.arange(n)),
        edgecolor="#121212",
        linewidth=0.28,
    )
    for i, count in enumerate(counts.values()):
        ax.text(i, count, str(count), ha="center", va="bottom", fontsize=10.5 if single else 8.6)
    ax.set(xlim=(-0.5, n - 0.5), ylim=(0, limit * 1.5))
    ax.axis("off")
    key = fig.add_axes([x, bottom + 0.142 / height, w, 0.07 / height])
    norm = BoundaryNorm(np.arange(n + 1), n, clip=True)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=palette), cax=key, orientation="horizontal")
    key.set_xticks(
        np.arange(n) + 0.5,
        [LABELS.get(c, c).replace("\n", " ") if single else LABELS.get(c, c) for c in counts],
    )
    font_size = (11 if n == 3 else 10) if single else (9 if n == 3 else 7.2)
    key.tick_params(axis="x", labelsize=font_size, length=0, pad=1, width=0.4)
    cb.outline.set_linewidth(0.35)


def render(grades, basemap, geo, output):
    """Use the same watershed centroids and hex sizes as the MSWEP maps."""
    size = len(grades)
    path = geo / ("russia_50k_ws.gpkg" if size == 991 else "partial_ws.gpkg")
    ws = gpd.read_file(path, columns=["gauge_id"])
    ws["gauge_id"] = ws["gauge_id"].astype(str)
    ws = ws.set_index("gauge_id", verify_integrity=True)
    if not grades.index.isin(ws.index).all():
        raise ValueError(f"Missing catchments in {path}")
    # Keep every reference polygon when selecting grid extent and radius.
    cols = ["period", "2017", "2018", "2019", "2020"]
    values = grades.rename(columns=str)[cols]
    numeric = values.apply(lambda c: c.map(PRIORITY))
    if numeric.isna().any().any():
        raise ValueError("Missing or invalid class")
    joined = ws.join(numeric)
    palette = ListedColormap([COLORS[c] for c in PRIORITY])
    for single in (True, False):
        keys = cols[:1] if single else cols[1:]
        stem = f"ABC_{size}_" + ("2008-2020" if single else "2017-2020")
        side = 1 if single else 2
        width, height = (6.38, 4.25) if single else (6.82, 4.89)
        fig, grids, radius, _ = hexes_plots_n(
            watersheds=joined,
            basemap_data=basemap,
            metric_cols=keys,
            label_list=[""] * len(keys),
            nrows=side,
            ncols=side,
            target_ws_per_hex=6.0,
            basemap_alpha=0.85,
            with_histogram=False,
            agg="max",
            area_weighted=False,
            min_overlap_share=0.15,
            list_of_limits=[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5],
            cmap_name=palette,
            figsize=(width, height),
        )
        for extra in fig.axes[len(keys) :]:
            extra.remove()
        order = list("ABC")
        if size == 303:
            order += ["ref"] if single else ["gap", "ref"]
        scale = ListedColormap([COLORS[c] for c in order])
        limit = max(values[k].value_counts().max() for k in keys)
        bounds = basemap.to_crs(grids[keys[0]].crs).total_bounds + [-70000, -70000, 70000, 50000]
        for i, k in enumerate(keys):
            occupied = grids[k].loc[grids[k]["count"] > 0]
            if occupied["count"].sum() != size or not occupied[f"max_{k}"].isin(PRIORITY.values()).all():
                raise ValueError(f"Invalid grid totals for {size}, {k}")
            ax = fig.axes[i]
            left, bottom = (i % side) / side, 1 - (i // side + 1) / side
            pad = 0.005
            top = 0.02 if single else 0.205
            ax.set_position(
                [
                    left + pad,
                    bottom + (0.695 if single else 0.602) / height,
                    1 / side - 2 * pad,
                    (height / side - (0.70 if single else 0.607) - top) / height,
                ]
            )
            ax.set_xlim(bounds[0], bounds[2])
            ax.set_ylim(bounds[1], bounds[3])
            ax.collections[0].set_linewidth(0.16 if not single else 0.28)
            ax.collections[0].set_rasterized(True)
            ax.collections[1].set_linewidth(0.11 if not single else 0.20)
            if not single:
                fig.text(
                    left + 0.25,
                    bottom + 0.5 - 0.015 / height,
                    k + " г.",
                    va="top",
                    ha="center",
                    fontsize=9.6,
                )
                fig.text(
                    left + 0.009,
                    bottom + 0.5 - 0.015 / height,
                    "абвг"[i] + ")",
                    va="top",
                    ha="left",
                    fontsize=9.4,
                )
            count = values[k].value_counts().reindex(order, fill_value=0).to_dict()
            if sum(count.values()) != size:
                raise ValueError(f"Unexpected class for {size}, {k}")
            margin = 0.12 if single and size == 991 else 0
            legend(
                fig, left + margin, bottom, 1 / side - 2 * margin, height, count, scale, single, limit
            )
            print(stem, k, len(occupied), round(radius, 3), count)
        fig.savefig(output / (stem + ".png"), dpi=520 if single else 540, facecolor="white")
        fig.savefig(output / (stem + ".pdf"), dpi=450, facecolor="white")
        plt.close(fig)


def main():
    """Load the assessment tables and project GIS layers and render both samples."""
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--input", type=Path, default=Path("data/derived/discharge_quality_six"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = read_classes(args.input)
    geo = args.data / "geometry"
    base = gpd.read_file(geo / "basemap_2023.gpkg", columns=[])
    family = "Times New Roman" if "Times New Roman" in font_manager.get_font_names() else "DejaVu Serif"
    args.output.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(
        {
            "font.family": family,
            "font.size": 10,
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
        }
    ):
        for size in (991, 303):
            render(
                table.loc[table["sample"] == size],
                base,
                geo,
                args.output,
            )


if __name__ == "__main__":
    main()
