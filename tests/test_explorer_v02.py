"""Synthetic fixtures only; NEVER report these as scientific model performance."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from ml.train_model import train
from ml.build_diagnostics_v02 import build
from shared.explorer_logic_v02 import (
    prediction_signature, depth_band_summary, score_distribution_percent, annual_flag_summary
)


def _fixture(tmp_path: Path):
    rng = np.random.default_rng(101)
    n = 260
    times = pd.date_range("2021-01-01", periods=n, freq="8D", tz="UTC")
    df = pd.DataFrame({
        "id": [f"SYNTHETIC-{i:04d}" for i in range(n)],
        "time": times,
        "magnitude": np.clip(rng.normal(3.7, .65, n), 3., 6.5),
        "depth_km": rng.uniform(-1, 45, n),
        "lat": rng.uniform(32, 42, n), "lon": rng.uniform(-125, -114, n),
        "source_url": [f"https://earthquake.usgs.gov/earthquakes/eventpage/SYNTHETIC-{i:04d}" for i in range(n)],
    })
    src = tmp_path / "source.csv"
    artifact = tmp_path / "model.joblib"
    df.to_csv(src, index=False)
    report = train(src, artifact, tmp_path / "validation.json", "2024-01-01", "2027-01-01")
    assert report["training"]["count"] > 100
    assert report["later_holdout"]["count"] > 30
    return src, artifact


def test_build_and_integrity(tmp_path):
    source, artifact = _fixture(tmp_path)
    dest = tmp_path / "diag.csv"
    manifest = tmp_path / "diag.metadata.json"
    result = build(source, artifact, dest, manifest)
    assert result["schema"] == "hazardscope-seismic-diagnostics-v0.2"
    assert result["training_observations"] + result["holdout_observations"] == 260
    assert hashlib.sha256(dest.read_bytes()).hexdigest() == result["derived_csv_sha256"]
    assert json.loads(manifest.read_text())["derived_csv_sha256"] == result["derived_csv_sha256"]
    actual = pd.read_csv(dest)
    assert actual["id"].nunique() == 260
    assert actual["anomaly_score"].between(0, 2).all()
    assert actual["reference_score_percentile"].between(0, 100).all()
    assert (actual["anomaly_score"] >= result["threshold"]).equals(actual["flagged"])
    assert actual["split"].value_counts().to_dict() == {
        "Training": result["training_observations"],
        "Holdout": result["holdout_observations"],
    }


def test_rejects_changed_source_data(tmp_path):
    src, artifact = _fixture(tmp_path)
    frame = pd.read_csv(src)
    frame.loc[0, "magnitude"] = 9.9
    frame.to_csv(src, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        build(src, artifact, tmp_path / "out.csv", tmp_path / "out.json")


def test_stale_prediction_and_display_helpers():
    initial = prediction_signature(4.7, 15, "california_bbox", "run-a")
    assert initial == prediction_signature(4.7, 15, "california_bbox", "run-a")
    assert initial != prediction_signature(5.35, 30.63, "california_bbox", "run-a")
    assert initial != prediction_signature(4.7, 15, "california_bbox", "run-b")
    frame = pd.DataFrame({
        "id": ["a", "b", "c", "d"], "time": ["2022-01-01", "2022-02-01", "2024-01-01", "2024-02-01"],
        "depth_km": [-0.2, 0.2, 15., 24.], "split": ["Training", "Training", "Holdout", "Holdout"],
        "anomaly_score": [.4, .5, .6, .7], "flagged": [True, False, False, True]
    })
    depth = depth_band_summary(frame)
    assert int(depth["observations"].sum()) == 4
    assert int(depth["flagged"].sum()) == 2
    hist = score_distribution_percent(frame, bins=4)
    assert all(abs(x-100) < .000001 for x in hist.groupby("split")["percentage"].sum())
    annual = annual_flag_summary(frame)
    assert annual["observed"].sum() == 4
