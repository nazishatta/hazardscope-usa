"""HazardScope Seismic Novelty Explorer v0.2 — isolated, local development ONLY.

Live predictions via the existing FastAPI HTTP endpoint; historical charts use
an explicitly generated and checked local derived snapshot. Does not load the
model artifact, retrain a model, alter the original app, or use production APIs.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

from shared.explorer_logic_v02 import (
    DEPTH_LABELS, annual_flag_summary, depth_band_summary,
    prediction_signature, score_distribution_percent,
)

ROOT = Path(__file__).resolve().parents[1]

def get_api_url():
    value = os.getenv("API_URL")
    if not value:
        try:
            value = st.secrets.get("API_URL")
        except FileNotFoundError:
            value = None
    return str(value or os.getenv("HAZARDSCOPE_API_URL") or "http://127.0.0.1:8000").rstrip("/")
DATA_CSV = ROOT / "artifacts/diagnostics_v02.csv"
DATA_META = ROOT / "artifacts/diagnostics_v02.metadata.json"
SOURCE_CSV = ROOT / "data/usgs_california_bbox_2018_2024.csv"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_api_state(url: str) -> tuple[dict, dict]:
    health_resp = requests.get(f"{url}/health", timeout=(3, 6))
    health_resp.raise_for_status()
    model_resp = requests.get(f"{url}/model-info", timeout=(3, 6))
    model_resp.raise_for_status()
    return health_resp.json(), model_resp.json()


@st.cache_data(show_spinner=False)
def load_checked_diagnostics(csv_path: str, meta_path: str, source_path: str,
                             csv_stamp: tuple, meta_stamp: tuple, source_stamp: tuple, model_id: str, csv_sha: str):
    """Reject stale/mismatched derived data rather than show misleading figures."""
    del csv_stamp, meta_stamp, source_stamp  # parts of cache key to refresh after files change
    p = Path(csv_path)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    if meta.get("schema") != "hazardscope-seismic-diagnostics-v0.2":
        raise ValueError("Unknown diagnostics schema")
    if meta.get("model_trained_utc") != model_id:
        raise ValueError("Diagnostics were computed using a different model training run")
    if meta.get("source_csv_sha256") != csv_sha:
        raise ValueError("Diagnostics source CSV does not match the API model")
    if not Path(source_path).is_file() or file_hash(Path(source_path)) != csv_sha:
        raise ValueError("Local source CSV does not match the trained model; stop and investigate")
    if meta.get("derived_csv_sha256") != file_hash(p):
        raise ValueError("Diagnostics CSV checksum mismatch; regenerate diagnostics")
    df = pd.read_csv(p)
    need = {"id", "time", "magnitude", "depth_km", "split", "anomaly_score", "flagged", "reference_score_percentile"}
    if not need.issubset(df.columns):
        raise ValueError("Diagnostics CSV is missing mandatory columns")
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="raise", format="mixed")
    parsed = df["flagged"].astype(str).str.lower().map({"true": True, "false": False})
    if parsed.isna().any():
        raise ValueError("Invalid flagged column")
    df["flagged"] = parsed.astype(bool)
    if not df["split"].isin(("Training", "Holdout")).all():
        raise ValueError("Unknown analysis split")
    tr = int(df["split"].eq("Training").sum())
    hold = int(df["split"].eq("Holdout").sum())
    if tr != int(meta["training_observations"]) or hold != int(meta["holdout_observations"]):
        raise ValueError("Diagnostics record counts do not match metadata")
    return df, meta


def safe_source(url: object) -> str | None:
    value = str(url)
    if value.startswith("https://earthquake.usgs.gov/earthquakes/eventpage/"):
        return value
    return None


def show_prediction(result: dict, latency_ms: float, received_utc: str):
    left, middle, right = st.columns([1.05, 1.0, 1.0])
    left.metric("Relative classification", result["classification"].replace("_", " ").title())
    middle.metric("Novelty score", f'{float(result["anomaly_score"]):.5f}')
    right.metric("Training-score percentile", f'{float(result["reference_score_percentile"]):.2f}th')
    st.caption("Percentile describes position among training-model scores. It is NOT a probability or a confidence estimate.")
    st.markdown("**Measurements actually submitted for this result**")
    st.write({"magnitude": result["magnitude"], "depth_km": result["depth_km"],
              "reference_region": result["reference_region"], "event_id": result.get("event_id"),
              "model_version": result["model_version"], "threshold": round(float(result["threshold"]), 5),
              "request_completed_utc": received_utc, "round_trip_ms": round(latency_ms)})
    if float(result["anomaly_score"]) >= float(result["threshold"]):
        st.warning("Model score crosses the training-defined novelty threshold. This is NOT an earthquake danger alert.")
    else:
        st.info("Score is below the training-defined novelty threshold. This does NOT establish safety.")
    st.caption(result.get("interpretation_caution", "This is descriptive novelty scoring, not a forecast."))
    st.caption("Manual inputs are hypothetical unless independently verified against a current USGS event record.")
    with st.expander("Inspect full FastAPI response"):
        st.json(result)
    blob = {"status": "DERIVED_API_INFERENCE", "analyzed_at_utc": received_utc,
            "round_trip_ms": round(latency_ms), "prediction": result,
            "interpretation": "No risk probability, forecasting, or verified event provenance"}
    st.download_button("Download prediction + interpretation (JSON)",
                       json.dumps(blob, indent=2).encode("utf-8"),
                       file_name="hazardscope_prediction_v02.json", mime="application/json")



def render_section():
    API = get_api_url()
    st.header("Seismic ML Intelligence")
    st.caption("HAZARDSCOPE USA · EXPLORATORY SEISMIC MACHINE LEARNING")
    st.warning("Historical novelty ≠ earthquake danger, forecast probability or safety assessment. This is a research demonstration, not a public hazard service.")

    ready = False
    health = {}
    model_info = {}
    try:
        health, model_info = get_api_state(API)
        ready = health.get("status") == "ready"
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Model API unavailable ({type(exc).__name__}). Start Uvicorn in Terminal 1; charts require the same loaded model.")

    if not ready:
        st.session_state.pop("v02_prediction", None)

    if ready:
        st.success(f'FastAPI connected · {model_info.get("model_version", "unknown model")}')
    else:
        st.info("API must be running to analyze new inputs or verify historical plots against the saved model.")

    analyze, explore, methods = st.tabs(["01  Analyze an observation", "02  Historical patterns", "03  Sources & limitations"])

    with analyze:
        st.subheader("Interpret a magnitude–depth combination")
        st.caption("This section sends a live HTTP POST to the existing FastAPI model. It never loads or retrains the model in Streamlit.")
        a, b = st.columns(2)
        with a:
            mag = st.number_input("Reported magnitude", min_value=-2.0, max_value=10.0,
                                  value=5.35, step=0.01, format="%.2f", key="v02_magnitude")
        with b:
            depth = st.number_input("Reported depth (km)", min_value=-20.0, max_value=750.0,
                                    value=30.63, step=0.01, format="%.2f", key="v02_depth")
        region = "california_bbox"
        st.caption("Reference population: California *geographic bounding box* (not exact state borders); model trained on 2018–2022 catalog observations.")
        model_identity = API + ":" + str(model_info.get("trained_utc", "no_api")) + ":" + str(model_info.get("model_version", "unknown"))
        current = prediction_signature(mag, depth, region, model_identity)
        previous = st.session_state.get("v02_prediction")
        if previous is not None and previous.get("signature") != current:
            st.session_state.pop("v02_prediction", None)
            st.info("Inputs or the loaded model changed. Previous results cleared; analyze again for these measurements.")
        if st.button("Analyze with FastAPI", type="primary", disabled=not ready):
            payload = {"magnitude": float(mag), "depth_km": float(depth), "reference_region": region}
            begin = time.monotonic()
            try:
                response = requests.post(f"{API}/predict", json=payload, timeout=(3, 15))
                response.raise_for_status()
                result = response.json()
                if (float(result["magnitude"]) != float(mag) or float(result["depth_km"]) != float(depth)
                        or result["reference_region"] != region or result["model_version"] != model_info["model_version"]):
                    raise ValueError("API output did not match submitted measurements/model")
                st.session_state["v02_prediction"] = {
                    "signature": current, "result": result,
                    "latency_ms": (time.monotonic() - begin) * 1000,
                    "received_utc": datetime.now(timezone.utc).isoformat(),
                }
            except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
                st.session_state.pop("v02_prediction", None)
                st.error(f"Prediction was not displayed: {type(exc).__name__}. Check FastAPI in Terminal 1.")
        saved = st.session_state.get("v02_prediction")
        if ready and saved is not None and saved["signature"] == current:
            st.divider()
            st.subheader("Result for the submitted measurements")
            show_prediction(saved["result"], saved["latency_ms"], saved["received_utc"])
        else:
            st.caption("No current result for these inputs. Click Analyze with FastAPI.")

    with explore:
        st.subheader("Reference catalog and later holdout")
        st.caption("These are precomputed **DERIVED** scores from the same saved model, not independently verified seismic anomalies. Historical records come from the local USGS catalog snapshot.")
        if not ready:
            st.error("Connect FastAPI before viewing model-derived diagnostics, so the model and dataset can be cross-checked.")
        elif not (DATA_CSV.is_file() and DATA_META.is_file()):
            st.info("Historical charts are not generated yet. In the workbench, run: `python -m ml.build_diagnostics_v02`, then refresh this tab.")
        else:
            if st.button("Load verified historical charts", key="v02_load_charts"):
                st.session_state["v02_charts_requested"] = True
            if st.session_state.get("v02_charts_requested"):
                try:
                    diag, details = load_checked_diagnostics(
                        str(DATA_CSV), str(DATA_META), str(SOURCE_CSV),
                        (DATA_CSV.stat().st_mtime_ns, DATA_CSV.stat().st_size),
                        (DATA_META.stat().st_mtime_ns, DATA_META.stat().st_size),
                        (SOURCE_CSV.stat().st_mtime_ns, SOURCE_CSV.stat().st_size),
                        str(model_info.get("trained_utc")), str(model_info.get("training_data_sha256"))
                    )
                    if (details["model_version"] != model_info["model_version"]
                        or float(details["threshold"]) != float(model_info["threshold"])
                        or int(details["training_observations"]) != int(model_info["train_count"])
                        or int(details["holdout_observations"]) != int(model_info["validation_count"])):
                        raise ValueError("Diagnostics do not match the API's current model")
                except (ValueError, TypeError, OSError, KeyError, pd.errors.ParserError, json.JSONDecodeError) as exc:
                    st.error(f"Historical charts blocked by integrity check: {type(exc).__name__}: {exc}")
                    st.code("python -m ml.build_diagnostics_v02", language="bash")
                else:
                    training = diag[diag.split == "Training"]
                    holdout = diag[diag.split == "Holdout"].copy()
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Training records", f"{len(training):,}")
                    c2.metric("Later holdout records", f"{len(holdout):,}")
                    c3.metric("Holdout flagged", f'{holdout.flagged.sum():,}')
                    c4.metric("Holdout flag share", f'{100 * holdout.flagged.mean():.2f}%')
                    st.caption("Training: before 2023-01-01 UTC. Holdout: 2023–2024. Flag shares are NOT model accuracy or real-world anomaly prevalence.")
                    st.caption(f'Source: USGS historical CSV snapshot · retrieved {details.get("source_retrieved_utc") or "date unavailable"} · model trained {details.get("model_trained_utc") or "date unavailable"} · data SHA-256 {str(details["source_csv_sha256"])[:14]}…')

                    st.markdown("#### A. Novelty score distribution")
                    st.caption("Each split is normalized to 100% of its own observations. Different sample sizes do not distort the comparison. Dashed rule: threshold based on training scores.")
                    hist = score_distribution_percent(diag, bins=30)
                    curve = alt.Chart(hist).mark_line(point=True, strokeWidth=2).encode(
                        x=alt.X("bin_center:Q", title="Novelty score (higher = more unusual)", scale=alt.Scale(zero=False)),
                        y=alt.Y("percentage:Q", title="Share within split (%)"),
                        color=alt.Color("split:N", title="Period", scale=alt.Scale(domain=["Training", "Holdout"], range=["#2563EB", "#B45309"])),
                        strokeDash=alt.StrokeDash("split:N", title="Period", scale=alt.Scale(domain=["Training", "Holdout"], range=[[1, 0], [7, 4]])),
                        tooltip=[alt.Tooltip("split:N", title="Period"), alt.Tooltip("bin_center:Q", title="Score bin center", format=".3f"),
                                 alt.Tooltip("percentage:Q", title="Share (%)", format=".2f"), alt.Tooltip("count:Q", title="Events")],
                    )
                    threshold_rule = alt.Chart(pd.DataFrame({"threshold": [details["threshold"]]})).mark_rule(color="#111827", strokeDash=[4, 4], size=2).encode(x="threshold:Q")
                    st.altair_chart((curve + threshold_rule).properties(height=300).interactive(), use_container_width=True)

                    st.markdown("#### B. Where unusual records occur in magnitude–depth space")
                    st.caption("Only later holdout records. **Color and marker shape** both distinguish flagged observations. Negative reported depths are retained here; the fitted model clips negative depths to zero for its feature.")
                    holdout["category"] = holdout["flagged"].map({True: "Above threshold", False: "Below threshold"})
                    tooltip = [alt.Tooltip("id:N", title="USGS ID"), alt.Tooltip("magnitude:Q", format=".2f"),
                               alt.Tooltip("depth_km:Q", title="Depth (km)", format=".2f"),
                               alt.Tooltip("anomaly_score:Q", title="Novelty score", format=".4f"),
                               alt.Tooltip("category:N", title="Model classification")]
                    scatter = alt.Chart(holdout).mark_point(filled=True, opacity=0.78, size=72).encode(
                        x=alt.X("magnitude:Q", title="Reported magnitude", scale=alt.Scale(zero=False)),
                        y=alt.Y("depth_km:Q", title="Reported depth (km)"),
                        color=alt.Color("category:N", title="Model novelty", scale=alt.Scale(domain=["Below threshold", "Above threshold"], range=["#64748B", "#B45309"])),
                        shape=alt.Shape("category:N", title="Model novelty", scale=alt.Scale(domain=["Below threshold", "Above threshold"], range=["circle", "triangle"])),
                        tooltip=tooltip,
                    ).properties(height=360)
                    st.altair_chart(scatter.interactive(), use_container_width=True)

                    st.markdown("#### C. Flag rates by reported depth")
                    st.caption("Labels above bars show **flagged / total observations** in each depth band. "
                               "Bar height shows the percentage flagged, not earthquake hazard or risk.")
                    depth_stats = depth_band_summary(holdout)
                    depth_stats["flag_fraction"] = [
                        f"{int(flagged):,} / {int(total):,}" if total else "0 / 0"
                        for flagged, total in zip(depth_stats["flagged"], depth_stats["observations"])
                    ]
                    dbar = alt.Chart(depth_stats).mark_bar().encode(
                        x=alt.X("depth_band:N", sort=DEPTH_LABELS, title="Reported depth band"),
                        # Extra headroom keeps the 100% bar label within the plot area.
                        y=alt.Y("flag_rate_pct:Q", title="Flagged observations (%)",
                                scale=alt.Scale(domain=[0, 110]),
                                axis=alt.Axis(values=[0, 20, 40, 60, 80, 100])),
                        color=alt.value("#B45309"),
                        tooltip=[alt.Tooltip("depth_band:N", title="Depth band"),
                                 alt.Tooltip("flag_fraction:N", title="Flagged / total"),
                                 alt.Tooltip("flag_rate_pct:Q", title="Flag share (%)", format=".2f")],
                    ).properties(height=270)
                    labels = alt.Chart(depth_stats).mark_text(dy=-9, fontSize=12, color="#334155").encode(
                        x=alt.X("depth_band:N", sort=DEPTH_LABELS),
                        y="flag_rate_pct:Q",
                        text=alt.Text("flag_fraction:N"))
                    st.altair_chart(dbar + labels, use_container_width=True)
                    # An accompanying table makes both numerators and denominators accessible
                    # without hovering, and explicitly shows the percentage for each band.
                    summary_table = depth_stats[["depth_band", "flagged", "observations", "flag_rate_pct"]].copy()
                    summary_table["flag_rate_pct"] = summary_table["flag_rate_pct"].round(2)
                    st.dataframe(
                        summary_table.rename(columns={"depth_band": "Depth band",
                                                      "flagged": "Flagged records",
                                                      "observations": "Total records",
                                                      "flag_rate_pct": "Flag rate (%)"}),
                        use_container_width=True, hide_index=True,
                    )
                    st.caption("For a band with zero observations, its flag percentage is undefined. "
                               "These are model threshold rates, NOT earthquake danger rates.")

                    st.markdown("#### D. Stability of the catalog comparison by year")
                    annual = annual_flag_summary(diag)
                    annual_chart = alt.Chart(annual).mark_bar().encode(
                        x=alt.X("year:N", title="Year"), y=alt.Y("flag_rate_pct:Q", title="Flagged within year (%)"),
                        color=alt.Color("split:N", scale=alt.Scale(domain=["Training", "Holdout"], range=["#2563EB", "#B45309"]), title="Period"),
                        tooltip=["year:N", "split:N", "observed:Q", "flagged:Q", alt.Tooltip("flag_rate_pct:Q", format=".2f")],
                    ).properties(height=260)
                    st.altair_chart(annual_chart, use_container_width=True)
                    st.caption("These annual rates depend on how the reference catalog was collected and where events occurred; they do not measure changes in underlying seismic risk.")

                    st.markdown("#### E. Inspect the highest-scoring holdout observations")
                    shown = holdout.sort_values("anomaly_score", ascending=False).head(30).copy()
                    if "source_url" in shown.columns:
                        shown["source_url"] = shown["source_url"].map(safe_source)
                    wanted = [x for x in ("id", "time", "magnitude", "depth_km", "anomaly_score", "reference_score_percentile", "flagged", "source_url") if x in shown]
                    link_cfg = {"source_url": st.column_config.LinkColumn("Original USGS record", display_text="View original data")} if "source_url" in shown else {}
                    st.dataframe(shown[wanted], hide_index=True, use_container_width=True, column_config=link_cfg)
                    st.caption("SOURCE URLs come from the downloaded historical snapshot, not a new USGS verification. IDs and event types must be rechecked for any scientific publication.")
                    st.download_button("Download historical derived scores (CSV)", diag.to_csv(index=False).encode("utf-8"),
                                       file_name="hazardscope_v02_derived_historical_scores.csv", mime="text/csv")

    with methods:
        st.subheader("Dataset, model and evidence trail")
        st.markdown("**OBSERVED** · USGS catalog records as downloaded at the historical query time (including magnitude, depth, ID, time, and source URL).")
        st.markdown("**DERIVED** · Scores, percentiles, threshold, depth-band summaries, and visualizations derived from the recorded measurements.")
        st.markdown("**ML** · Isolation Forest scoring against its 2018–2022 historical training reference; later holdout 2023–2024.")
        st.markdown("**NOT VERIFIED** · Ground-truth anomaly status, all event types, location-specific completeness, and per-event depth uncertainty.")
        st.markdown("[Official USGS earthquake catalog documentation](https://earthquake.usgs.gov/fdsnws/event/1/)")
        if ready:
            st.markdown("#### Live model metadata (from FastAPI /model-info)")
            st.json(model_info, expanded=False)
            st.caption("Only the California-area bounding-box reference is supported by the current model. Other geographies require retraining and a separate audit.")
        if DATA_META.exists():
            with st.expander("Local historical diagnostics provenance"):
                try:
                    st.json(json.loads(DATA_META.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    st.error("Local diagnostics metadata could not be read.")
        st.markdown("#### Method limitations")
        st.write("The 95th-percentile threshold selects about 5% of training observations by construction. Holdout selection rates may differ because catalog composition, depth measurements and magnitude distributions change. The model uses magnitude and log-transformed, nonnegative-clipped depth; depth sensitivity is substantial in the current audit.")
        st.write("No verified positive/negative anomaly labels were used. We cannot infer classification accuracy, predictive skill, future event probability or safety from these results. Official hazard guidance must come from appropriate government agencies.")
        st.caption("Development-only interface. Does not edit, commit, push or deploy the original HazardScope repository or live application.")
