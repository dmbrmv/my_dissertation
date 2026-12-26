import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analytics.clustering import (
    perform_hierarchical_clustering,
    prepare_landscape_features,
    relabel_clusters_by_medoid,
)


def test_chapter1_preprocessing_and_ward_guards() -> None:
    data = pd.DataFrame(
        {"plain": [1.0, 2.0, 3.0, 4.0], "skewed": [0.0, 1.0, 9.0, 99.0]},
        index=["40", "30", "20", "10"],
    )
    scaled = prepare_landscape_features(data, list(data), ["skewed"])

    np.testing.assert_allclose(scaled.mean().to_numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(ddof=0).to_numpy(), 1.0, atol=1e-12)

    with pytest.raises(ValueError, match="Euclidean"):
        perform_hierarchical_clustering(scaled, n_clusters=2, metric="cityblock")


def test_medoid_relabeling_is_identifier_stable() -> None:
    data = pd.DataFrame(
        [[0.0], [2.0], [10.0], [12.0]],
        index=["20", "10", "40", "30"],
    )

    labels = relabel_clusters_by_medoid(data, np.array([9, 9, 4, 4]))

    np.testing.assert_array_equal(labels, [1, 1, 2, 2])


def test_hybrid_strata_preserve_intersections_and_sample_size() -> None:
    root = Path(__file__).parents[1]
    tables = Path(os.environ.get("CHAPTER1_OUT", root / "outputs/chapter_one")) / "tables"
    if not tables.exists() and "CHAPTER1_OUT" not in os.environ:
        data = Path(os.environ.get("PHD_DATA", root / "data"))
        tables = data / "res_20260827/chapter_one/tables"
        if not tables.exists():
            pytest.skip("Run the three Chapter 1 notebooks to verify the empirical grouping")
    mapping = pd.read_csv(tables / "gauge_hybrid_mapping.csv")
    selection = pd.read_csv(tables / "hybrid_stratum_selection.csv")
    sensitivity = pd.read_csv(tables / "hybrid_stratum_weight_sensitivity.csv")

    assert len(mapping) == 996
    assert mapping["hybrid_combo"].nunique() == 58
    assert (mapping["intersection_size"] == 1).groupby(mapping["hybrid_combo"]).first().sum() == 9
    assert mapping["hybrid_stratum_id"].nunique() == 18

    stratum_sizes = mapping.groupby("hybrid_stratum_id").size()
    assert (int(stratum_sizes.min()), int(stratum_sizes.max())) == (31, 87)
    assert (mapping.groupby("hybrid_stratum_id")["hydro_cluster"].nunique() == 1).all()
    assert (mapping.groupby("hybrid_combo")["hybrid_stratum_id"].nunique() == 1).all()

    exact = mapping["intersection_size"] >= 30
    assert (mapping.loc[exact, "hybrid_stratum_definition"] == mapping.loc[exact, "hybrid_combo"]).all()
    assert mapping.loc[exact, "hybrid_stratum_id"].nunique() == 10
    assert mapping.loc[~exact, "hybrid_stratum_id"].nunique() == 8

    eligible = selection.loc[selection["n_below_30"] == 0, "k"]
    assert int(eligible.max()) == 18
    stable = sensitivity[sensitivity["hydrological_weight"].between(0.575, 0.700)]
    np.testing.assert_allclose(stable["ari_vs_0_60"], 1.0)
    assert (stable["n_cross_hydrological"] == 0).all()
