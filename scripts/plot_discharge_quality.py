"""Plot six-criterion annual discharge-quality grades and the 2008–2020 modal grade.

Run after scripts.assess_discharge_quality, for example:

    pixi run --frozen python -m scripts.plot_discharge_quality \
        --data data --input data/derived/discharge_quality_six --output figures/discharge_quality_six

Nearby symbols are separated at print scale. The same layout is used for
every year. No grades are combined across gauges or averaged spatially.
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
from scipy.spatial import cKDTree

from src.plots.maps import _plot_basemap, _plot_points
from src.plots.styling_utils import get_russia_projection

COLORS = {"A": "#83C5A3", "B": "#F7E8A4", "C": "#E8A2A2", "gap": "#ffffff", "ref": "#98bfea"}
LABELS = {"gap": "Пропуски", "ref": "Мало опорных лет"}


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


def separate_symbols(points: np.ndarray, distance: float) -> np.ndarray:
    """Move colliding pairs apart symmetrically, retaining native map coordinates elsewhere."""
    pos = points.copy()
    for _ in range(1200):
        i, j = cKDTree(pos).query_pairs(distance, output_type="ndarray").T
        if not len(i):
            break
        diff = pos[i] - pos[j]
        length = np.linalg.norm(diff, axis=1)
        if length.min() == 0:
            raise ValueError("Coincident gauge coordinates")
        if length.min() >= distance * 0.9999:
            break
        delta = diff * ((distance / length - 1) * 0.48)[:, None]
        np.add.at(pos, i, delta)
        np.add.at(pos, j, -delta)
    if np.linalg.norm(pos - points, axis=1).max() >= 3 * distance or cKDTree(pos).query_pairs(
        distance * 0.999
    ):
        raise ValueError("Check symbol overlap or excessive displacement")
    return pos


def legend(fig, left, bottom, width, height, counts, palette, single, limit):
    """Align the frequency bars with the categorical colour key."""
    n = len(counts)
    x = left + width * 0.089
    w = width * 0.848
    ax = fig.add_axes([x, bottom + 0.306 / height, w, 0.375 / height])
    ax.bar(
        np.arange(n),
        list(counts.values()),
        width=0.995,
        color=palette(np.arange(n)),
        edgecolor="#121212",
        linewidth=0.28,
    )
    for i, count in enumerate(counts.values()):
        ax.text(i, count, str(count), ha="center", va="bottom", fontsize=11.5 if single else 13)
    ax.set(xlim=(-0.5, n - 0.5), ylim=(0, limit * 1.25))
    ax.axis("off")
    key = fig.add_axes([x, bottom + 0.23 / height, w, 0.075 / height])
    norm = BoundaryNorm(np.arange(n + 1), n, clip=True)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=palette), cax=key, orientation="horizontal")
    key.set_xticks(np.arange(n) + 0.5, [LABELS.get(c, c) for c in counts])
    font_size = (11.5 if n == 3 else 10.1) if single else (13 if n == 3 else 10)
    key.tick_params(axis="x", labelsize=font_size, length=0, pad=1, width=0.4)
    cb.outline.set_linewidth(0.35)


def render(points, base, projection, output):
    """Write a period map and four annual panels with the same gauge coordinates."""
    n = len(points)
    xy = np.c_[points.geometry.x, points.geometry.y]
    x0, y0, x1, y1 = base.total_bounds + [-50000, -70000, 50000, 20000]
    width = 6.38
    mapw = width - 0.04
    maph = mapw * (y1 - y0) / (x1 - x0)
    size = 5 if n == 991 else 8
    outline = 0.18
    spacing = (np.sqrt(size) + outline + 0.09) * (x1 - x0) / (72 * mapw)
    coords = separate_symbols(xy, spacing)
    if not np.all((coords > [x0, y0]) & (coords < [x1, y1])):
        raise ValueError("Gauge outside the basemap")
    panel = points.set_geometry(gpd.points_from_xy(*coords.T, crs=projection.proj4_init))
    for single in [True, False]:
        keys = ["period"] if single else [2017, 2018, 2019, 2020]
        stem = f"ABC_{n}_" + ("2008-2020" if single else "2017-2020")
        columns = 1 if single else 2
        panelh = maph + 0.76 + (0.03 if single else 0.36)
        height = panelh * columns
        fig = plt.figure(figsize=(width * columns, height))
        order = list("ABC")
        if n == 303:
            order += ["ref"] if single else ["gap", "ref"]
        palette = ListedColormap([COLORS[c] for c in order])
        # Match the frequency scale across years, rounding up to the nearest ten.
        limit = max(panel[key].value_counts().max() for key in keys)
        if not single:
            limit = (limit + 9) // 10 * 10
        for i, col in enumerate(keys):
            x = (i % 2) / columns
            y = (columns - 1 - i // 2) / columns
            ax = fig.add_axes(
                [
                    x + 0.02 / (width * columns),
                    y + 0.737 / height,
                    mapw / (width * columns),
                    maph / height,
                ],
                projection=projection,
            )
            ax.axis("off")
            _plot_basemap(ax, base, projection.proj4_init)
            ax.collections[0].set_linewidth(0.2)
            ax.collections[0].set_alpha(0.81)
            vals = panel[col]
            counts = {c: int(vals.eq(c).sum()) for c in order}
            if sum(counts.values()) != n:
                raise ValueError(f"Unexpected class in {stem} / {col}")
            shown = [c for c in order if counts[c]]
            _plot_points(
                ax,
                panel,
                col,
                palette,
                len(shown),
                markers_list=["h"] * len(shown),
                color_list=[COLORS[c] for c in shown],
                base_marker_size=size,
                base_linewidth=outline,
            )
            ax.get_legend().remove()
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            for code, coll in zip(shown, ax.collections[1:], strict=True):
                np.testing.assert_allclose(coll.get_offsets(), coords[vals.to_numpy() == code])
                np.testing.assert_allclose(coll.get_facecolors()[0], mpl.colors.to_rgba(COLORS[code]))
            if not single:
                fig.text(
                    x + 0.25,
                    y + (panelh - 0.03) / height,
                    f"{col} г.",
                    ha="center",
                    va="top",
                    fontsize=15,
                )
                fig.text(
                    x + 0.011,
                    y + (panelh - 0.03) / height,
                    "абвг"[i] + ")",
                    ha="left",
                    va="top",
                    fontsize=14,
                )
            margin = (0.126 if n == 991 else 0.047) if single else 0.007
            legend(
                fig,
                x + margin / columns,
                y,
                (1 - 2 * margin) / columns,
                height,
                counts,
                palette,
                single,
                limit,
            )
            print(stem, col, counts)
        fig.savefig(output / (stem + ".png"), dpi=520 if single else 360, facecolor="white")
        fig.savefig(output / (stem + ".pdf"), facecolor="white")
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
    projection = get_russia_projection()
    base = gpd.read_file(geo / "basemap_2023.gpkg", columns=[]).to_crs(projection.proj4_init)
    base.geometry = base.geometry.simplify(700, preserve_topology=True)
    gauges = gpd.read_file(geo / "russia_gauges.gpkg", columns=["gauge_id"]).to_crs(
        projection.proj4_init
    )
    gauges["gauge_id"] = gauges.gauge_id.astype(str)
    gauges = gauges.set_index("gauge_id", verify_integrity=True).loc[table.index]
    if not gauges.geom_type.eq("Point").all() or gauges.geometry.is_empty.any():
        raise ValueError("Expected one point per gauge")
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
                gauges.join(table).loc[table["sample"] == size].sort_index(),
                base,
                projection,
                args.output,
            )


if __name__ == "__main__":
    main()
