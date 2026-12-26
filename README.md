# Daily streamflow modelling in Russian river basins

Can a regional model estimate daily discharge in a catchment without local calibration? This repository contains the code for Dmitrii Abramov’s doctoral research on small and medium-sized rivers in Russia.

The study compares HBV, GR4J, random forests and long short-term memory (LSTM) networks. It also examines how precipitation inputs affect the results and what LSTM states reveal about snow storage and melt.

| Experiment | Gauges | What is compared |
| --- | ---: | --- |
| [Model comparison](notebooks/c2_CommonTest_2017_2020.ipynb) | 991 | Daily discharge from four models at the same gauges |
| [Spatial transfer](scripts/compare_discharge_quality.py) | 303 | Regional LSTM predictions at gauges held out of training |
| [Observation checks](src/timeseries_stats/discharge_quality.py) | 1,294 | Each annual hydrograph against other complete years at that gauge |
| [Snow reconstruction](notebooks/c3_MSWEP_2017_2020.ipynb) | 991 | Held-out errors with and without LSTM states |

The observation record covers **2008–2020**. The model comparison uses **2017–2020**. The archived test period ends on 30 December 2020. Individual notebooks also contain earlier experiments with different samples and dates.

## Start with the tests

The [hydrograph tests](tests/test_discharge_quality.py) use synthetic daily series. One test checks whether the method distinguishes a delayed snowmelt peak from a weak response. The [comparison test](tests/test_discharge_comparison.py) checks that a suspect hydrograph and a low model score occur at the same gauge in the same year.

From the repository root, use Python 3.12 on macOS or Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 pandas==2.3.3 pytest==9.0.2
python -m pytest -q tests/test_discharge_quality.py tests/test_discharge_comparison.py
```

## Install the research environment

The [Pixi manifest](pixi.toml) and [shared lock file](pixi.lock) cover Apple Silicon (`osx-arm64`) and x86-64 Linux (`linux-64`). Run these commands from the repository root on either machine.

```bash
pixi install --locked
pixi run --frozen test
```

The tests use synthetic inputs. One integration test also checks the Chapter 1 tables when available. [Linux CI](https://github.com/dmbrmv/my_dissertation/actions/workflows/pixi-linux.yml) runs the tests and checks the three assessment commands when the environment changes.

| Platform | Pixi version used | Additional tools |
| --- | --- | --- |
| Apple Silicon | 0.63.2 | Start JupyterLab with `pixi run --frozen lab` |
| Linux x86-64 | 0.70.2 | IPython kernel, pip, Optuna and CMA-ES for calibration |

Both platforms use Python 3.12, NumPy 1.26.4 and pandas 2.3.3. The shared lock uses format 6 so Pixi 0.63.2 can read it. Pixi 0.70.2 may suggest an upgrade. Use `--locked` for installation and `--frozen` for ordinary runs. Running `pixi lock` or `pixi lock --check` with 0.70.2 can rewrite the file in format 7.

The five notebooks run without the neural network training stack. Training a network additionally requires PyTorch and NeuralHydrology.

## Reproduce the chapter analyses

Use the five notebooks below in order. The first three rebuild the catchment groups. The other two evaluate archived calculations without retraining the models. The research archive is stored separately. Set `PHD_DATA` to its absolute path or make it available as `data/` in the repository root.

1. **Catchment groups.** Run [landscape](notebooks/c1_0_GeoClustering.ipynb), [flow regime](notebooks/c1_1_HydroClustering.ipynb) and [joint classification](notebooks/c1_2_HybridClustering.ipynb). The 996 gauges define 18 groups. The model comparison retains the original group of each of its 991 gauges.
2. **Streamflow.** [The common test](notebooks/c2_CommonTest_2017_2020.ipynb) recomputes MSWEP NSE from daily pairs, compares four precipitation sources and matches annual grades to model scores. It also checks the separate 303-gauge transfer sample. The ERA5-Land run for the regional network uses the weather series used in training (`compatible_e5l.parquet`). The transfer experiment uses epoch 11.
3. **Snow.** [The MSWEP analysis](notebooks/c3_MSWEP_2017_2020.ipynb) selects components on 2017–2018 correlations. It checks the same components in 2019–2020 and recomputes snow errors from daily regression predictions.

<details>
<summary><strong>Notebook inputs and output locations</strong></summary>

| Variable | Default | Contents |
| --- | --- | --- |
| `CAMELS_RU_RELEASE` | `$PHD_DATA/CAMELS_RU_v1.0` | CAMELS-RU attributes, discharge and forcing files |
| `QUALITY_DIR` | `$PHD_DATA/derived/discharge_quality_six` | Annual A–C grades from the assessment below |
| `CHAPTER1_OUT` | `outputs/chapter_one` in the repository | Generated tables, figures and input checksums. Choose a fresh directory to keep earlier runs. |
| `C3_OUT` | `$PHD_DATA/derived/chapter3_mswep_2017_2020/run_272686d0/Chapter_3_MSWEP_2017-2020_results` | `targets.npz`, correlation profiles and summaries under `corr/`, predictions and network metrics under `decoder/` |

Chapter 1 also uses the gauge and basemap files under `$PHD_DATA/geometry`. Chapter 2 reads both scores and daily predictions under `$PHD_DATA/derived/common_test_2017_2020/{main991,all303_available_pairs}`. Open the notebooks with a Python kernel from the project environment. Use the same environment variables throughout.

</details>

## Find the research code

| Task | Entry points |
| --- | --- |
| Group catchments by physical attributes and flow regime | [Catchment attributes](src/constants/features.py) · [Clustering](src/analytics/clustering.py) |
| Inspect the conceptual models | [HBV](src/models/hbv/hbv.py) · [GR4J](src/models/gr4j/model.py) · [CemaNeige](src/models/gr4j/cema_neige.py) |
| Explore random forests | [Gauge-specific](src/models/rfr/) · [Regional](src/models/rfr_spatial/) |
| Explore LSTM training and predictions | [Training](scripts/lstm_train_simple.py) · [Predictions](scripts/predict/) · [NeuralHydrology configurations](archive/neural_forecast/launch_configs/) |
| Evaluate discharge and hydrological signatures | [Flow statistics](src/hydro/) · [Metrics](src/timeseries_stats/metrics.py) · [Signature errors](src/timeseries_stats/hydrological_signatures.py) |
| Interpret LSTM states | [Held-out correlations and snow errors](src/analytics/lstm_holdout.py) · [Plotting functions](src/plots/lstm_states.py) |
| Revisit earlier processing steps | [Catchment delineation](archive/data_builders/) · [Meteorological grids](archive/meteo_grids_parser/) · [HydroATLAS](archive/hydroatlas_parser/) |

The [archive](archive/) preserves earlier workflows and configurations. Neural network training uses [NeuralHydrology](https://github.com/neuralhydrology/neuralhydrology).

## Compare observed hydrographs with model performance

The [screening algorithm](scripts/assess_discharge_quality.py) assigns annual grades using observed discharge, MSWEP precipitation, and ERA5-Land air temperature and snow water equivalent. It does this before reading model scores.

| Grade | Meaning |
| --- | --- |
| **A** | The available checks detected no warning signs. |
| **B** | One type of shape anomaly was detected — a constant segment, a linear rise or fall, or an isolated spike. |
| **C** | At least two types of shape anomaly occurred, or a critical check flagged negative flow, missing rainfall response or weak snowmelt response. |

Years with gaps in discharge or fewer than five other complete years with nonnegative discharge receive a separate status. The final day of 2020 is optional. Grade C identifies records for review. It does not establish that the observations are wrong.

The [comparison script](scripts/compare_discharge_quality.py) checks whether grade C and a Nash–Sutcliffe efficiency (NSE) below 0.5 occur at the same gauge in the same year. All four models must fall below 0.5 in the main sample. Only the regional LSTM is evaluated in the transfer sample. Each matching gauge is counted once.

The [maps](scripts/plot_discharge_quality.py) show the most severe available grade in each hexagon. The bars count gauges.

<details>
<summary><strong>Run the full assessment with the research archive</strong></summary>

### Inputs

The [public dataset on Zenodo](https://zenodo.org/records/8432070) describes the observations. The commands below require the separate research archive, including the input manifests, grids and model scores.

Set `PHD_DATA` to the root of your local archive and `ERA5_LAND_MASK` to an ERA5-Land GRIB file with a 0.1° land mask covering the study area.

| Path under `PHD_DATA` | Contents |
| --- | --- |
| `nc_all_q/`, `ws_related_meteo/nc_concat/` | Per-gauge NetCDF inputs for the main and transfer samples |
| `meteo_grids_2024/snow_and_subsurface/` | Daily snow water equivalent and spatial weights |
| `geometry/` | Catchment polygons and basemap in GeoPackage format |
| `derived/common_test_2017_2020/neural/` | Gauge lists and SHA-256 checksums in `inputs991.csv` and `inputs303.csv` |
| `derived/common_test_2017_2020/main991/`, `derived/common_test_2017_2020/all303_available_pairs/` | MSWEP model scores in Parquet format |

### Commands

Run from the repository root. Each run creates a fresh output directory and checks the input files against the manifests.

```bash
: "${PHD_DATA:?Set PHD_DATA to your local data directory}"
: "${ERA5_LAND_MASK:?Set ERA5_LAND_MASK to the land-mask GRIB file}"
mkdir -p outputs && run_dir=$(mktemp -d ./outputs/quality-XXXXXX) || exit 1
pixi run --frozen python -m scripts.assess_discharge_quality \
  --data "$PHD_DATA" --land-mask "$ERA5_LAND_MASK" --output "$run_dir/grades"
pixi run --frozen python -m scripts.compare_discharge_quality \
  --input "$run_dir/grades" --scores "$PHD_DATA/derived/common_test_2017_2020" \
  --output "$run_dir/scores"
pixi run --frozen python -m scripts.plot_discharge_quality \
  --data "$PHD_DATA" --input "$run_dir/grades" --output "$run_dir/maps"
export QUALITY_DIR="$PWD/$run_dir/grades"
```

The `grades` directory contains the annual grades and each gauge’s most frequent grade. The `scores` directory contains annual and four-year NSE by gauge. The `maps` directory contains PNG and PDF figures for both samples.

</details>

## Research and attribution

For reproducible citations, include the [repository URL](https://github.com/dmbrmv/my_dissertation) and the exact commit used. Cite the [dataset](https://zenodo.org/records/8432070) separately when using its records.

<details>
<summary><strong>Related publications, presentations and database registrations</strong></summary>

### Publications

1. Ayzel, G.; Kurochkina, L.; Abramov, D.; Zhuravlev, S. Development of a Regional Gridded Runoff Dataset Using Long Short-Term Memory (LSTM) Networks. *Hydrology* 2021, 8, 6 - <https://doi.org/10.3390/hydrology8010006>

2. Abramov, D.; Ayzel, G.; Nikitin, O. Towards the Unified Approach for Obtaining Hydro-Meteorological and Landscape Characteristics for River Catchments. *CEUR Workshop Proceedings* 2021, 2930, 106–111 - <http://ceur-ws.org/Vol-2930/paper_14.pdf>

3. Ayzel, G.; Abramov, D. OpenForecast: An Assessment of the Operational Run in 2020–2021. *Geosciences* 2022, 12, 67 - <https://doi.org/10.3390/geosciences12020067>

4. Kononykhin, D.; Mozikov, M.; Mishtal, K.; Kuznetsov, P.; Abramov, D.; Sotiriadi, N.; Maximov, Y.; Savchenko, A. V.; Makarov, I. From Data to Decisions: Streamlining Geospatial Operations with Multimodal GlobeFlowGPT. *Proceedings of the 32nd ACM International Conference on Advances in Geographic Information Systems (SIGSPATIAL '24)* 2024, 649–652 - <https://dl.acm.org/doi/10.1145/3678717.3691248>

5. Moreido, V. M.; Terskii, P. N.; Abramov, D. V. Assessing the Reproduction Quality of Meteorological Characteristics by Several Atmospheric Reanalysis Models on the Territory of Crimean Peninsula. *Water Resources* 2024, 51, 873–881 - <https://doi.org/10.1134/S0097807824701215>

### Conference presentations

- **ITHPC 2021** (Khabarovsk): "Towards the unified approach for obtaining hydro-meteorological and landscape characteristics for river catchments"
- **Hydrometeorological Trends 2022** (Irkutsk): "On the application of global information sources in hydrological modeling using machine learning methods"
- **ITHPC-2023** (Khabarovsk): "Development of a database of hydrological, meteorological and physiographic characteristics for watersheds in the Russian Federation"
- **Vinogradov Readings 2023** (St. Petersburg): "Modeling daily discharge of small and medium rivers of Russia using deep machine learning methods"

### Database registrations

1. **Database Registration № 2024623169**: "Unified Model-Oriented Database of Historical Hydrometeorological Information for Regions with Expected Increase in Hydrological Risks" (2024)

2. **Database Registration № 2023622478**: "Database of Water Levels and Discharges with Associated Meteorological and Physiographic Characteristics of River Watersheds of the Russian Federation for 2008-2020" (2023)

</details>

<details>
<summary><strong>Acknowledgements</strong></summary>

- Russian Federal Service for Hydrometeorology (Roshydromet)
- State Hydrological Institute, Saint Petersburg
- ECMWF for ERA5/ERA5-Land data
- NASA/JAXA for IMERG data
- Global Precipitation Climatology Centre (GPCC)
- HydroATLAS database contributors
- NeuralHydrology library developers
- PAO Sberbank ESG Risk Division
- All contributors and researchers involved in this project

</details>

## Contact and licence

[Dmitrii Abramov](mailto:dmbrmv96@gmail.com)

This project is licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0), which allows free copying, distribution, and adaptation of materials for both scientific and commercial purposes while preserving authorship.
