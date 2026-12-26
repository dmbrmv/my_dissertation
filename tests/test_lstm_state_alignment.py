import numpy as np
import pandas as pd
import pytest

from src.plots.lstm_states import plot_cell_meteo_exemplars


def test_lstm_state_plot_rejects_mismatched_dates() -> None:
    with pytest.raises(ValueError, match="date_index length"):
        plot_cell_meteo_exemplars(
            "evaporation",
            pd.DataFrame([[0.5]], index=["1"]),
            np.zeros((1, 2, 1)),
            ["1"],
            lambda *_: np.zeros(2),
            pd.date_range("2017-01-01", periods=1),
        )
