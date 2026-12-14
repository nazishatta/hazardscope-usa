<div align="center">

# HazardScope USA

**Natural-hazard research observatory**

Multi-hazard visual analytics · Geospatial exploration · Interpretable seismic machine learning

Nazish Atta | MS Data Science | George Washington University | DATS 6401

[![Launch application](https://img.shields.io/badge/Launch-live_application-087F8C?style=for-the-badge)](https://hazardscope-usa.streamlit.app/)
[![Product demo](https://img.shields.io/badge/Demo-5_minutes-164B69?style=for-the-badge)](Video/Final_Project_Video.mp4)
[![Presentation](https://img.shields.io/badge/Presentation-PDF-A58B50?style=for-the-badge)](Project_Slides/Final_Project_Presentation.pdf)

[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)](https://hazardscope-usa.onrender.com/docs)
[![Python](https://img.shields.io/badge/Runtime-Python-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Training-PyTorch-EE4C2C)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E)](https://scikit-learn.org/)

| Interactive workspaces | Earthquake-only records | Temporal holdout | Served models |
| :---: | :---: | :---: | :---: |
| **7** | **4,019** | **753** | **3** |

</div>

**Navigate:** [What it does](#1-what-it-does) · [Where it runs](#2-where-it-runs) · [Repository](#3-what-is-in-the-repository) · [Local setup](#4-run-locally) · [Limitations](#5-limitations) · [AI use](#6-ai-use)

> Educational research only. Historical novelty is not earthquake danger, a forecast, or a probability of harm. Follow official agency warnings in emergencies.


## 1. What it does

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

### Try a realistic research task

1. [Open the public dashboard](https://hazardscope-usa.streamlit.app/) and select Seismic ML Intelligence.
2. In Event analyzer, select a frozen catalog event or enter hypothetical magnitude and depth values.
3. Run comparative inference; inspect the scores, reference percentiles, fixed thresholds and reconstruction errors.
4. Explore Neural laboratory and Model reliability to understand how results were generated and how methods disagree. Export available results for further analysis.

### Interface gallery

These earlier local captures illustrate the assignment interactions.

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

### Seismic ML Intelligence

<details>
<summary><strong>Explore the seven ML research subviews</strong></summary>

| Subview | Analytical task |
|---|---|
| Overview | Compare historical novelty rates and model agreement |
| Event analyzer | Score hypothetical measurements or a frozen catalog event with the comparative Isolation Forest and autoencoder |
| Spatial intelligence | Inspect historical epicenters and hypocenters in linked and 3D views |
| Neural laboratory | Review training history and trace a forward pass through the trained autoencoder |
| Model reliability | Explore threshold sensitivity, agreement, seed variation and live response surfaces |
| Scientific evidence | Inspect the frozen catalog, methods, model provenance and limitations |
| Legacy explorer | Use the original Isolation Forest and its historical diagnostics |

</details>

#### Reference data and evaluation


The frozen USGS query selected magnitude ≥3 from 2018 through 2024 in a California-area bounding box (32–42.2° N, 125–114° W). Global sidebar filters do not redefine this reference. The original catalog contains 4,021 records. A later classification audit excluded explosion `nn00670366` and mining explosion `us7000gdri` from the earthquake-only catalog while preserving the original magnitude, depth and time of retained records. Both catalogs have the same 753 holdout events (2023–2024). Their 2018–2022 development sets have 3,268 and 3,266 records, respectively.

Models use magnitude and `log1p(max(depth_km, 0))`, then standardize both features using their fitting partition. Negative depths remain in the source CSV. Each Isolation Forest fits on its own full development partition with 200 trees and seed 42. The one-component PCA baseline and the PyTorch autoencoder fit on 2,983 records from 2018–2021. The autoencoder uses the 283 records from 2022 for early stopping. Its layers are 2→8→1→8→2, with Tanh hidden activations and a linear bottleneck and output. Seed 42 is the predefined primary run. PCA is historical only. Live autoencoder inference uses the exported weights and NumPy.

Each fixed threshold is the empirical 95th percentile of its 2018–2022 development scores. That population includes the autoencoder's internal validation year. Records at or above the cutoff are flagged. The later holdout is reserved for descriptive evaluation.

| Model | Fixed cutoff (rounded) | Holdout flags | Flag rate |
|---|---:|---:|---:|
| Legacy Isolation Forest v0.1 | 0.60922612 | 82/753 | 10.89% |
| Earthquake-only Isolation Forest v0.4 | 0.60753725 | 85/753 | 11.29% |
| PCA reconstruction baseline | 1.97945154 | 58/753 | 7.70% |
| Autoencoder, seed 42 | 2.07735401 | 64/753 | 8.50% |

The two forests agreed on 80 flagged events. Among the three earthquake-only methods, 632 events were flagged by none, 42 by exactly one, 72 by exactly two and seven by all three. Autoencoder seeds 42–46 flagged 64, 75, 47, 44 and 48 holdout events, respectively (5.84–9.96%). The holdout has no verified anomaly labels. These figures describe novelty relative to the chosen reference and help compare model behavior. They do not measure supervised accuracy, forecast skill or hazard probability. Different fitting periods and model score definitions limit direct comparisons.

The [frozen datasets](data), [event classification evidence](evidence/ml_research/v03) and [forest comparison evidence](evidence/ml_research/v04) are included. The model builder checks both source hashes and creates validation reports, diagnostics and reconstruction scores under `artifacts/`. See the [inference API](docs/INFERENCE_API.md) for request and response details.

<details>
<summary><strong>Geographic analysis: spatial and attribute joins</strong></summary>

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

#### 1 · Spatial join: which region contains each point?

USGS coordinates are tested against **2024 Census state-equivalent polygons** with Shapely's `covers(point)` predicate. This includes points on polygon boundaries. A point may remain unmatched because it is **offshore, outside the supplied polygons, or invalid**. The app exposes matched/unmatched totals and the reasons for unassigned records; unmatched epicenters are **not silently assigned to the nearest state**.

#### 2 · Attribute join: what is the regional denominator?

State counts are joined to **2024 ACS one-year total population** (`B01003_001E`) using a **two-character text FIPS key**. Text keys preserve leading zeroes such as `01`; absent or invalid denominators are not replaced with zero.

$$
\text{Recorded events per million residents}=\frac{\text{Matched USGS events in state}}{\text{ACS state population}}\times 1{,}000{,}000
$$

The result is a **descriptive normalization over a selected reporting window**, *not* a probability of an earthquake affecting a resident. National queries cover an approximate contiguous-U.S. bounding box; unqueried Alaska, Hawaii and territories are not interpreted as zero-event regions.

#### 3 · Map design and reading rules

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

</details>

<details>
<summary><strong>Coordinated views and DBSCAN sensitivity</strong></summary>

HazardScope implements coordinated selection and DBSCAN sensitivity analysis as distinct analytical interactions.

#### Coordinated earthquake analysis

**User action:** select a **UTC day** in the daily earthquake bar chart (or through the day selector).
**Linked result:** the adjacent **magnitude-versus-depth scatterplot** filters to that day's recorded events; clearing the selection restores the full fetched population.

This is a **selection-to-data-filter interaction**, distinct from a playback animation. A newly retrieved dataset should be interpreted with its own filter state.

#### DBSCAN: compare neighborhoods, not cluster numbers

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

</details>

---

## 2. Where it runs

The application supports both local execution and public deployment. Streamlit renders the dashboard, retrieves source data and reads historical diagnostics. FastAPI serves three trained models; PCA is a historical baseline only.

| Component | Public deployment | Local address |
|---|---|---|
| Streamlit client | [Launch dashboard](https://hazardscope-usa.streamlit.app/) | http://localhost:8505 |
| FastAPI server | [API documentation](https://hazardscope-usa.onrender.com/docs) | http://127.0.0.1:8000/docs |
| Readiness | [Check all three models](https://hazardscope-usa.onrender.com/ready) | http://127.0.0.1:8000/ready |

### Architecture

```mermaid
flowchart LR
    U[Browser] --> C[Streamlit client]
    C <-->|HTTP / JSON| S[FastAPI server]
    C --> D[Source APIs]
    C --> H[Historical diagnostics]
    S --> M[Legacy IF / Comparative IF / Autoencoder]
    F[Frozen USGS catalogs] --> T[Offline training and evaluation]
    T --> M
    T --> H
```

The public client runs on Streamlit Community Cloud (Python 3.14); the backend runs on Render (Python 3.13.15). Both use `deployment/community-render`, which must be retained while these deployments depend on it. The deployment changes were merged into `main` in PR #9. Public hosting uses free-tier plans.

The deployment uses a packaged reference snapshot enabled through `HAZARDSCOPE_SNAPSHOT = "1"` in the cloud client. This supplies the historical ML reference artifacts; it does not make historical data live. Local rebuilding remains supported. Configure `API_URL` and `COMPARATIVE_API_URL` to the same Render base URL in Streamlit secrets. Never commit secret values.

### Deployment acceptance

| Check | Evidence / status |
|---|---|
| Render deployment and three model readiness | Successful deployment and ready response, December 13, 2026 |
| Public original URL without sign-in | Author verified in Chrome Incognito |
| Anonymous live inference | Author confirmed successful |
| Seven workspace interactions | Author confirmed working |
| Cold-start recovery | Author reported pass; elapsed recovery time and retry count not recorded |

These are manual acceptance results, not continuous uptime monitoring or exhaustive cross-platform tests.

---

## 3. What is in the repository

| Path | Purpose |
|---|---|
| `client/app.py` | Streamlit entry point. Direct runtime pins are in `client/requirements.txt`. |
| `server/main.py` | Unified FastAPI entry point. Direct runtime pins are in `server/requirements.txt`. |
| `app.py`, `src/` | Client implementation, visualizations and assets |
| `backend/` | Legacy and comparative API implementation |
| `shared/` | Shared feature transformations, analytical logic and validated inference contracts |
| `ml/` | Model reconstruction via `build_all.py`, offline training via `train_model.py` and `train_autoencoder.py`, and forest diagnostics via `build_diagnostics_v02.py` |
| `data/` | Frozen source datasets, query metadata and checksums |
| `.streamlit/config.toml` | Tracked dashboard configuration. Local secrets are ignored. |
| `docs/assets/` | Interface screenshots used in the README gallery |
| `evidence/` | Archived Week 11–12 assignment figures in `week11_12/` and frozen classification and model-comparison evidence in `ml_research/` |
| `tests/` | Regression and integration tests |
| `artifacts/` | Generated locally; excluded from Git |
| `deploy/`, `render.yaml` | Cloud snapshot and deployment configuration |
| [`Project_Slides/`](Project_Slides/) | Final 11-slide academic presentation ([PDF](Project_Slides/Final_Project_Presentation.pdf)) |
| [`Video/`](Video/) | Five-minute narrated product demonstration ([MP4](Video/Final_Project_Video.mp4)) |

### Official data sources and freshness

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
- **Weather displays:** forecast playback steps through model-derived hours in UTC. The national atmospheric background is illustrative. The state header shows timestamped Open-Meteo reference-point weather and can be made static.
- **Emergency use:** consult official agencies. An absence of an alert in a fetched snapshot does not prove safety.

---

## 4. Run locally

### 1. Clone the repository

```bash
git clone https://github.com/nazishatta/hazardscope-usa.git
cd hazardscope-usa
```

### 2. Install dependencies and rebuild models

Run these commands from the repository root with Python 3.13 for the combined client, server and test environment, and Python 3.11 for offline PyTorch training. The project uses pinned direct dependencies for the runtime and a separate pinned training manifest. The local transitive dependency snapshot in `requirements-lock.txt` is specific to the development Mac. Package availability on other platforms may differ. Installing dependencies, retrieving live data and loading some basemap assets require network access.

```bash
python3.13 -m venv .venv-runtime
python3.11 -m venv .venv-torch
.venv-runtime/bin/python -m pip install -r requirements-dev.txt
.venv-torch/bin/python -m pip install -r ml/requirements-training.txt
.venv-runtime/bin/python -m pip check
.venv-torch/bin/python -m pip check
.venv-runtime/bin/python -m ml.build_all --torch-python .venv-torch/bin/python
```

The builder verifies frozen dataset hashes, trains both Isolation Forest versions, generates diagnostics, and trains the five-seed autoencoder/PCA experiment. It preserves complete existing artifact groups and stops on partial groups. Only load locally generated, trusted joblib files. Rebuilding is not expected to produce byte-identical files across platforms; numerical regression checks are required. Do not delete existing research outputs to test rebuilding; use an isolated copy.

### 3. Start the server

Terminal 1 (keep running):

```bash
.venv-runtime/bin/python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
```

### 4. Start the client

Terminal 2 (keep running):

```bash
API_URL=http://127.0.0.1:8000 .venv-runtime/bin/python -m streamlit run client/app.py --server.port 8505
```

Open http://localhost:8505 and check all three models with `curl -fsS http://127.0.0.1:8000/ready`. FastAPI serves the live OpenAPI interface at http://127.0.0.1:8000/docs. See the [API guide](docs/INFERENCE_API.md) for all nine routes, contracts and a verified example. `API_URL` can also be configured in Streamlit secrets. A legacy `COMPARATIVE_API_URL` override, if set, must point to the same unified server.

### Optional Census configuration

For uncached ACS population retrieval, set `CENSUS_API_KEY` in the environment or `.streamlit/secrets.toml`. Obtain your own key from the Census Bureau; never commit it. Other workspaces and historical ML analysis can be explored without this key. Census joins may be unavailable until the key and source services are accessible.

### Tests and verification

```bash
.venv-runtime/bin/python -m pytest -q
# With the unified API still running:
.venv-runtime/bin/python tests/test_http_week12.py --base-url http://127.0.0.1:8000
```

The automated suite covers response contracts, runtime failures, scientific calculations and dashboard behavior. An isolated local source snapshot rebuilt the artifacts and passed 142 regression tests and seven live legacy HTTP checks on Intel macOS (Python 3.13.15 runtime, Python 3.11.16 training). A focused Chrome check exercised live prediction, the activation trace and surface downloads. Deployment preparation subsequently reported 144 passing regression tests, including deployment checks. This is a reported test result, not a live CI badge or a new independent test run. The separate HTTP script checks the running server’s legacy endpoints and invalid-input handling. For a reconstruction check, compare the regenerated validation reports and diagnostics to the holdout table above. The dataset sidecar files record the expected SHA-256 hashes. To verify the source files separately on macOS:

```bash
shasum -a 256 data/usgs_california_bbox_2018_2024.csv data/reference_v04/earthquake_only_4019.csv
```

Compare the results to the `csv_sha256` values in the adjacent `.metadata.json` files.

---

## 5. Limitations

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
<summary><strong>▶ Why source measures should not be summed into one “hazard score”</strong></summary>

An earthquake **event**, a FEMA **declaration**, an NWS **warning**, a river station **discharge reading** and an Open-Meteo **forecast value** have different populations, geographic units, collection periods and meanings. Their counts are not directly additive, and a visually larger number does not automatically indicate a greater threat. *Cross-source research* exists to make those distinctions explicit.

</details>

**Hosting and scientific reliability**

- Render free-tier services can sleep after inactivity; first requests may be delayed or require a retry. Readiness is available at the link above.
- Public browser acceptance does not establish continuous availability, high-concurrency capacity or compatibility with all browsers and operating systems.
- The ML reference is limited to a California-area bounding box and two input features. No verified anomaly labels are available. Across five autoencoder seeds the holdout flag rate ranges from 5.84% to 9.96%; among the three earthquake-only methods, 114 of 753 events (15.14%) are flagged by exactly one or two methods. Neither disagreement nor agreement establishes ground-truth accuracy.
- Reference percentiles are empirical ranks, not calibrated probabilities.


---

## 6. AI use

**Nazish Atta** · MS Data Science · George Washington University
[GitHub profile](https://github.com/nazishatta) · [HazardScope USA repository](https://github.com/nazishatta/hazardscope-usa)

**Third-party data and services:** USGS, U.S. Census Bureau/ACS, NWS, NOAA/NHC/NCEI, NIFC, FEMA and Open-Meteo remain credited to their respective publishers and subject to their own terms. This project does not imply their endorsement.

**AI-use disclosure (author to confirm before submission).** I used ChatGPT for planning, review, and drafting explanations. I used OpenAI Codex for implementation assistance, debugging, writing and running regression tests, browser verification, and documentation edits. These tools contributed to code, documentation, presentation revisions and demonstration narration planning. I take responsibility for the submitted work, including model choices, scientific claims, and interpretation. Before submission, I will confirm that this disclosure accurately reflects my own contribution and meets the course AI-use policy.

**Code license:** No repository license has been verified. **Do not assume the project is MIT-licensed** or that external data are relicensed by this README.

**Educational research only. For warnings or emergency decisions, follow official agencies.**
