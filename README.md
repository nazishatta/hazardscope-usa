# HazardScope USA

**Natural-hazard research observatory | George Washington University | Nazish Atta**

[Source repository](https://github.com/nazishatta/hazardscope-usa) · [Run locally](#run-locally) · [Scientific findings](#seismic-ml-intelligence) · [Sources](#official-data-sources--freshness)

## What it does

**Research question:** How can recorded U.S. hazards, active warnings, geographic context, and model-derived atmospheric conditions be explored together—without mistaking event counts, data-density patterns, or visual animations for physical risk?

HazardScope supports students and exploratory hazard researchers with seven interactive workspaces. The seismic ML workspace extends the geographic analysis with a fixed historical California-area reference, comparative novelty scoring and model interpretation. This is an educational research application, not an emergency warning system.

| Workspace | Analytical purpose |
|---|---|
| 01 · Disaster history | Historical hurricanes, tsunami origins, wildfire perimeters, river discharge and FEMA declarations |
| 02 · Wind streamlines | Sampled 10-meter model wind vectors, adjustable particle playback, speed and pressure fields |
| 03 · Earthquakes | USGS epicenters, chronological density, Census/ACS joins, linked charts and DBSCAN |
| 04 · Active alerts & tsunami | NWS warning geometry, severity, urgency and expiration |
| 05 · Cross-source research | Separate source counts and animated point-weather forecasts |
| 06 · Seismic ML Intelligence | Historical chronology, WebGL maps, 3D hypocenters, linked Altair views, comparative inference, neural activations, threshold sensitivity and evidence |
| 07 · Methods & sources | Source provenance, freshness and limitations |

## Where it runs

The final version is designed for local execution with one Streamlit client and one FastAPI server. The [earlier public dashboard](https://hazardscope-usa.streamlit.app/) is not evidence of deployment of this final client–server version. Final cloud deployment is not verified.

```mermaid
flowchart TD
  U[Browser] --> C[Streamlit client :8505]
  C --> S[Unified FastAPI :8000]
  C --> D[Official source APIs and historical diagnostics]
  S --> M[Locally generated IF v0.1, IF v0.4 and autoencoder]
  F[Frozen USGS catalogs] --> T[Offline model training and diagnostics]
  T --> M
  T --> D
```

## Seismic ML Intelligence

The frozen USGS catalog covers 2018–2024, magnitude ≥3, in an approximate California-area bounding box (32–42.2° N, 125–114° W), not the exact state boundary. The original catalog contains 4,021 records; a later USGS classification audit identified two non-earthquake records. The earthquake-only catalog contains 4,019 records: 3,266 development observations (2018–2022) and 753 later holdout observations (2023–2024). Original measurements were retained rather than silently replaced with revised catalog measurements.

Both features are magnitude and `log1p(max(depth_km, 0))`, standardized using the relevant fitting partition. Isolation Forest uses 200 trees and seed 42. The PyTorch autoencoder has architecture 2→8→1→8→2, Tanh hidden activations and a linear one-dimensional bottleneck and output. It fits on 2018–2021 (2,983 records), uses 2022 (283 records) for internal validation and early stopping, and retains seed 42 as the predefined primary run. PCA with one component provides a historical linear reconstruction baseline. The two reconstruction models use the same fitting partition; Isolation Forest fits on 2018–2022. The primary novelty thresholds are empirical 95th percentiles of development scores; the holdout is not used to calibrate them.

| Model | Later holdout flags | Flag rate |
|---|---:|---:|
| Isolation Forest v0.4 | 85/753 | 11.29% |
| PCA | 58/753 | 7.70% |
| Autoencoder, seed 42 | 64/753 | 8.50% |

Of 753 holdout records, 632 were flagged by none, 42 by exactly one, 72 by exactly two and 7 by all three. Across five autoencoder seeds, holdout flag rates ranged from 5.84% to 9.96%. These are descriptive novelty rates and model disagreements, not accuracy, sensitivity, specificity or calibrated risk. Different fitting periods limit direct comparison. The original Isolation Forest v0.1 is retained as a legacy reference (4,021 records, 82/753 holdout flags).

The live API returns scores, empirical percentiles, classifications, reconstruction errors and actual intermediate neural activations. Response surfaces evaluate hypothetical input combinations; they are not geographic hazard forecasts. PCA is historical only. Training uses PyTorch; live autoencoder inference uses exported numerical parameters and NumPy. Cross-environment inference was checked against all 4,019 saved scores (maximum absolute difference approximately 4.04e-6; no flag mismatches in that check).

Historical datasets and provenance are included under `data/`; classification audit and Isolation Forest comparison evidence are under `evidence/ml_research/`. Generated model files and diagnostics are rebuilt locally.

## Interface gallery

The following are earlier local-session screenshots, not evidence of the final version's runtime or public deployment.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/assets/earthquake-density.jpg" alt="Local HazardScope earthquake-density animation showing recorded event concentrations" width="100%"><br><strong>Seismic density</strong><br><sub>Recorded epicenters build into geographic concentration patterns.</sub></td>
<td width="50%" valign="top"><img src="docs/assets/dbscan.jpg" alt="Local HazardScope DBSCAN clustering map with grouped earthquake epicenters and gray noise points" width="100%"><br><strong>DBSCAN clustering</strong><br><sub>Compare geographic neighborhoods while retaining unclustered noise points.</sub></td>
</tr>
<tr>
<td valign="top"><img src="docs/assets/coordinated.jpg" alt="Linked daily earthquake counts and filtered magnitude-depth scatterplot" width="100%"><br><strong>Coordinated analysis</strong><br><sub>Select a day to update a second chart from the same USGS records.</sub></td>
<td valign="top"><img src="docs/assets/windflow.jpg" alt="WindFlow visualization based on sampled model wind vectors" width="100%"><br><strong>WindFlow</strong><br><sub>Illustrative particles move through a sampled wind-vector field.</sub></td>
</tr>
<tr><td colspan="2" valign="top"><img src="docs/assets/forecast.jpg" alt="Animated hourly forecast chart for a selected weather metric" width="100%"><br><strong>Hourly weather-model forecast</strong><br><sub>Playback walks through hourly model values; it does not imply live measured weather movement.</sub></td></tr>
</table>



## The geographic analysis

The core assignment uses **one point dataset** and two explicit joins. USGS bounding boxes define the **API query footprint**; they are **not** substitutes for the later Census point-in-polygon join.

```mermaid
flowchart TD
    A[USGS catalog: earthquake epicenters] --> B[Validate coordinates and attributes]
    B --> C[Spatial join: point covered by state polygon]
    D[2024 Census state boundaries] --> C
    C --> E[Matched state FIPS + counted unmatched points]
    F[ACS 2024: total population] --> G[Attribute join on text state FIPS]
    E --> G
    G --> H[Recorded earthquakes per 1 million residents]
    H --> I[Quantile-class state choropleth]
    E --> J[Epicenter point layer]
    I --> K[Layered thematic map + counts + caveats]
    J --> K
```

### 1 · Spatial join: which region contains each point?

USGS coordinates are tested against **2024 Census state-equivalent polygons** with Shapely's `covers(point)` predicate. This includes points on polygon boundaries. A point may remain unmatched because it is **offshore, outside the supplied polygons, or invalid**. The app exposes matched/unmatched totals and the reasons for unassigned records; unmatched epicenters are **not silently assigned to the nearest state**.

### 2 · Attribute join: what is the regional denominator?

State counts are joined to **2024 ACS one-year total population** (`B01003_001E`) using a **two-character text FIPS key**. Text keys preserve leading zeroes such as `01`; absent or invalid denominators are not replaced with zero.

$$
\text{Recorded events per million residents}=\frac{\text{Matched USGS events in state}}{\text{ACS state population}}\times 1{,}000{,}000
$$

The result is a **descriptive normalization over a selected reporting window**, *not* a probability of an earthquake affecting a resident. National queries cover an approximate contiguous-U.S. bounding box; unqueried Alaska, Hawaii and territories are not interpreted as zero-event regions.

### 3 · Map design and reading rules

| Element | Encoding / safeguard |
|:--|:--|
| **Polygon fill** | Selected state-level recorded-event rate or raw event count |
| **Classification** | Quantile breaks, at most five observed classes; duplicate breaks collapse rather than inventing distinctions |
| **Point overlay** | USGS epicenter locations; symbol size reflects magnitude |
| **Projection** | Albers USA for the U.S. polygon/epicenter views |
| **Exclusions** | Unmatched points counted; unqueried regions identified; query caps/coverage limits disclosed |
| **Source vintage** | Census polygons 2024 and ACS population 2024 |
| **Data export** | Joined regional table and fetched earthquake records available in the app |

<details>
<summary><strong>▶ Why a low-color choropleth can be correct</strong></summary>

For short windows or high magnitude thresholds, very few states may have recorded events. Equal values must not be artificially split into different color classes. The implementation reports the **actual number of observed classes**, which can be fewer than five. Broader date windows may be more informative, but also change the population of records being analyzed.

</details>

---

## Coordinated views & DBSCAN

HazardScope implements coordinated selection and DBSCAN sensitivity analysis as distinct analytical interactions.

### Coordinated earthquake analysis

**User action:** select a **UTC day** in the daily earthquake bar chart (or through the day selector).
**Linked result:** the adjacent **magnitude-versus-depth scatterplot** filters to that day's recorded events; clearing the selection restores the full fetched population.

This is a **selection-to-data-filter interaction**, distinct from a playback animation. A newly retrieved dataset should be interpreted with its own filter state.

### DBSCAN: compare neighborhoods, not cluster numbers

DBSCAN runs on **the fetched epicenter coordinates** with **haversine distance**. Latitude and longitude are converted to radians before clustering, and `eps` is expressed to users in kilometers.

| Control | What it means |
|:--|:--|
| `eps` | Maximum neighborhood distance for density connectivity, in kilometers |
| `min_samples` | Minimum number of observations in a neighborhood for a core point, **including the point itself** |
| Noise `−1` | Valid epicenters that do not join a dense group at the selected settings; counted and rendered distinctly |
| Run A / Run B | Different `eps` values applied to the **same fetched observations**, with the same `min_samples` |

**Parameter rationale.** The default local radius (75 km) and `min_samples = 3` are **exploratory choices** for geographically local concentrations, not geologic fault-zone thresholds. A broader comparison radius tests whether neighboring points become connected or whether noise points join groups. Users can change the values in the app.

The animated comparison keeps the earthquake coordinates **fixed**. It alternates between *calculated classifications*, reports clusters and noise for each run, and compares **actual co-clustered point pairs and noise transitions**—**not** Cluster 1 in Run A to Cluster 1 in Run B, because label numbers are arbitrary.

```mermaid
flowchart LR
    P[Same fetched USGS epicenters] --> A[Run A: local eps]
    P --> B[Run B: broader eps]
    A --> C[Membership and noise comparison]
    B --> C
    C --> D[Pairs newly grouped / separated]
    C --> E[Noise joining / leaving groups]
    D --> F[Interpretation without relying on label IDs]
    E --> F
```

<details>
<summary><strong>▶ Interpreting animation, cluster envelopes and noise</strong></summary>

- **Animation:** switches between parameter settings; the earth does not move, and the display does not forecast future earthquakes.
- **Translucent envelopes:** draw around observed cluster point extents; they do **not** represent official fault lines, an `eps`-radius coverage area, or hazard boundaries.
- **Noise (`−1`):** retained observations, not an algorithm failure or invalid data. Both count and share matter.
- **Sensitivity:** cluster totals may stay constant while memberships change. If both runs identify identical memberships, that is a valid finding and should be reported as such.
- **Sampling:** API caps, a narrow time window, and magnitude/depth thresholds can materially change the clusters.

</details>

---

## Official data sources & freshness

| Provider | Used for | Interpretation and limitations |
|:--|:--|:--|
| [USGS Earthquake Catalog](https://earthquake.usgs.gov/fdsnws/event/1/) | Reported earthquake coordinates, time, magnitude and depth | Recorded catalog events for the fetched query; bounding rectangles can cross state or national boundaries |
| [U.S. Census Bureau](https://www.census.gov/geographies/mapping-files/time-series/geo/carto-boundary-file.html) | 2024 state boundaries | Geography for actual point-in-polygon assignment; generalized cartographic polygons |
| [ACS API](https://api.census.gov/data/2024/acs/acs1.html) | 2024 one-year total population | External denominator; requires matching geography and valid population values |
| [NWS Alerts API](https://www.weather.gov/documentation/services-web-api) | Active alerts and official alert/zone geometry | Alerts are administrative warnings, not physical event counts or predicted storm tracks |
| [NOAA NHC](https://www.nhc.noaa.gov/data/) | Recorded hurricane best-track histories | Six-hourly fixes; connecting them is not a new observation or proof of damage |
| [NOAA/NCEI Tsunamis](https://www.ncei.noaa.gov/products/natural-hazards/tsunamis-earthquakes-volcanoes/tsunamis) | Historical tsunami source events | Source origins are not affected-coast measurements or modeled wave propagation |
| [NIFC WFIGS](https://data-nifc.opendata.arcgis.com/) | Historical wildfire perimeters | Geometry-derived display points are not exact ignition locations |
| [USGS Water Services](https://waterservices.usgs.gov/) | Selected station discharge histories | Discharge is not equivalent to a confirmed flood; station sample is not nationwide coverage |
| [OpenFEMA](https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries) | Disaster declaration records | Administrative records; deduplication, source limits and incomplete retrieval matter |
| [Open-Meteo](https://open-meteo.com/en/docs) | Sampled wind field, point weather and hourly forecasts | Model-derived estimates and forecasts, not individual sensor readings |

### What “live” means here

- **On-demand retrieval:** source data are fetched by explicit controls; some sources can be rechecked by optional auto-refresh while the browser session is connected.
- **Caching:** recent requests may be reused for short intervals. The app shows fetch metadata and warns about stale filter combinations.
- **Historical playback:** accelerated presentation of records, not real-time hazard motion.
- **WindFlow:** particles are numerically advected through one sampled model wind field; they are not physical tracked air parcels.
- **Weather animation:** compressed playback across *forecast hours*, not weather happening in accelerated real time.
- **Emergency use:** consult official agencies. An absence of an alert in a fetched snapshot does not prove safety.

---

## Run locally

Run commands from the repository root. The tested development environment is Intel macOS with Python 3.13.15 for runtime and Python 3.11.16 for offline PyTorch training. Install compatible Python 3.13 and 3.11 interpreters first. The exact dependency versions were captured locally; clean installation and cross-platform availability must be verified. Internet is needed for dependency installation, live sources and some map assets.

```bash
# After obtaining the final project branch or submission archive:
python3.13 -m venv .venv-client
python3.13 -m venv .venv-server
python3.11 -m venv .venv-torch
.venv-client/bin/python -m pip install -r client/requirements.txt
.venv-server/bin/python -m pip install -r server/requirements.txt
.venv-torch/bin/python -m pip install -r ml/requirements-training.txt
.venv-server/bin/python -m ml.build_all --torch-python .venv-torch/bin/python
```

The builder verifies frozen dataset hashes, trains both Isolation Forest versions, generates diagnostics, and trains the five-seed autoencoder/PCA experiment. It preserves complete existing artifact groups and stops on partial groups. Only load locally generated, trusted joblib files. Rebuilding is not expected to produce byte-identical files across platforms; numerical regression checks are required. Do not delete existing research outputs to test rebuilding; use an isolated copy.

Terminal 1 (keep running):

```bash
.venv-server/bin/python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (keep running):

```bash
API_URL=http://127.0.0.1:8000 .venv-client/bin/python -m streamlit run client/app.py --server.port 8505
```

Open http://localhost:8505. API documentation: http://127.0.0.1:8000/docs. `/health` checks the legacy model, `/ready` checks all three loaded models, `/models` reports comparative metadata. Prediction routes are `/predict`, `/predict-batch`, `/predict/compare`, `/predict/surface`, and `/predict/activations`. `API_URL` can also be configured in Streamlit secrets. A legacy `COMPARATIVE_API_URL` override, if set, must point to the same unified server.

### Optional Census configuration

For uncached ACS population retrieval, set `CENSUS_API_KEY` in the environment or `.streamlit/secrets.toml`. Obtain your own key from the Census Bureau; never commit it. Other workspaces and historical ML analysis can be explored without this key. Census joins may be unavailable until the key and source services are accessible.

### Tests and verification

```bash
python3.13 -m venv .venv-test
.venv-test/bin/python -m pip install -r requirements-dev.txt
.venv-test/bin/python -m pytest -q
.venv-test/bin/python tests/test_http_week12.py --base-url http://127.0.0.1:8000
```

Development verification as of December 9, 2026: 42 automated tests passed and seven legacy live HTTP checks passed against the unified server; `/ready` reported all three models ready. These checks are not model accuracy metrics. Clean reconstruction, dependency portability and full browser interaction testing remain to be established. The local dependency snapshot is in `requirements-lock.txt`.

## What is in the repository

| Path | Purpose |
|---|---|
| `client/` | Streamlit entry point and pinned direct dependencies |
| `server/` | Unified API entry point and pinned direct dependencies |
| `app.py`, `src/` | Client implementation, visualizations and assets |
| `backend/` | Legacy and comparative API implementation |
| `shared/` | Shared feature transformations and analytical logic |
| `ml/` | Offline training, model builder, diagnostics and training requirements |
| `data/` | Frozen source datasets and provenance |
| `evidence/` | Scientific audit and prior verification evidence |
| `tests/` | Regression and integration tests |
| `artifacts/` | Generated locally; excluded from Git |

## Limitations, visualization integrity and accessibility

**Interpretation safeguards**

- Earthquake event densities and rates are **not** probability forecasts, shaking intensity or validated risk scores.
- State selection for USGS queries is approximate until the separate point-in-polygon join; don't infer nationwide rankings from state-only fetches.
- DBSCAN is sensitive to the query window, magnitude/depth filters, sample size and chosen neighborhood radius.
- Cluster hulls are graphical outlines; neither cluster groups nor unclustered observations establish faults or future earthquake activity.
- Animated hurricane tracks, tsunami pulses and wildfire representations are illustrative renderings of historical records, not physical simulations.
- Forecast and wind-grid values represent model estimates. Do not interpret them as direct observations for every map pixel.
- Source caps, source-dependent record definitions, missing geometries and geographic mismatches can affect comparisons.

**Accessibility and user control**

The interface uses text labels, legend keys, selectable controls and data tables in addition to graphic encodings. Motion-enabled views include playback controls where implemented. **Comprehensive keyboard, assistive-technology, reduced-motion and mobile accessibility testing has not been completed**; do not regard the visuals as fully accessibility-certified.

<details>
<summary><strong>▶ Why the six sources should not be summed into one “hazard score”</strong></summary>

An earthquake **event**, a FEMA **declaration**, an NWS **warning**, a river station **discharge reading** and an Open-Meteo **forecast value** have different populations, geographic units, collection periods and meanings. Their counts are not directly additive, and a visually larger number does not automatically indicate a greater threat. *Cross-source research* exists to make those distinctions explicit.

</details>

---

## Author, attribution & responsible use

**Nazish Atta** · MS Data Science · George Washington University
[GitHub profile](https://github.com/nazishatta) · [HazardScope USA repository](https://github.com/nazishatta/hazardscope-usa) · [Earlier dashboard](https://hazardscope-usa.streamlit.app/)

**Third-party data and services:** USGS, U.S. Census Bureau/ACS, NWS, NOAA/NHC/NCEI, NIFC, FEMA and Open-Meteo remain credited to their respective publishers and subject to their own terms. This project does not imply their endorsement.

**AI-assisted development (author review required):** ChatGPT assisted with code drafting, visualization refinements, API integration, test generation, debugging and documentation.
The author executed training, local tests and application checks and supplied the results for review.
Model choices, scientific claims, chart interpretation and the final submission remain the author’s responsibility.
AI assistance is not independent evidence of model performance; only executed checks are reported as passed.

**Code license:** No repository license has been verified. **Do not assume the project is MIT-licensed** or that external data are relicensed by this README.

**Educational research only. For warnings or emergency decisions, follow official agencies.**
