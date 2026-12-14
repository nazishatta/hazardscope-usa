"""Run from repository root with the client interpreter and a server interpreter argument."""
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import requests
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
url = "http://127.0.0.1:18761"
os.environ.update(API_URL=url, COMPARATIVE_API_URL=url, HAZARDSCOPE_SNAPSHOT="1",
                  OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
subprocess.run([sys.argv[1], "deploy/snapshot.py"], check=True)
start = time.monotonic()
server = subprocess.Popen([sys.argv[1], "-m", "uvicorn", "server.main:app", "--host",
                           "127.0.0.1", "--port", "18761", "--workers", "1",
                           "--limit-concurrency", "12", "--no-access-log"])
try:
    while True:
        assert server.poll() is None and time.monotonic() - start < 90
        try:
            response = requests.get(url + "/ready", timeout=3)
            response.raise_for_status()
            assert response.json()["status"] == "ready"
            break
        except requests.ConnectionError:
            time.sleep(.1)
    print("Ready seconds", round(time.monotonic() - start, 2))
    from src import ml_intelligence as legacy, ml_comparative_dashboard as cmp
    assert cmp.api_url() == legacy.get_api_url() == url
    _, info = legacy.get_api_state(url)
    d, meta = legacy.load_checked_diagnostics(
        str(legacy.DATA_CSV), str(legacy.DATA_META), str(legacy.SOURCE_CSV),
        (), (), (), info["trained_utc"], info["training_data_sha256"])
    assert len(d) == 4021 and d.loc[d.split == "Holdout", "flagged"].sum() == 82
    data, history, report, forest = cmp.load_data(())
    models = cmp.current_models()
    assert models.isolation_forest.threshold == forest["threshold"]
    assert models.autoencoder.threshold == report["autoencoder_runs"][0]["threshold"]
    print("Historical records and training rows", len(d), len(data), len(history))
    event = dict(magnitude=5.35, depth_km=30.63, reference_region="california_bbox")
    for route, payload in [("compare", event), ("activations", event), ("surface", {"resolution": 60})]:
        assert cmp.request("/predict/" + route, payload)
    assert requests.post(url + "/predict-batch", json={"events": [event]*500}, timeout=120).json()["count"] == 500
    subprocess.run([sys.executable, "tests/test_http_week12.py", "--base-url", url], check=True)
finally:
    server.terminate()
    server.wait()
    print("Peak child RSS including server", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

with patch("requests.sessions.Session.request", side_effect=requests.ConnectionError("offline")) as calls:
    app = AppTest.from_file(str(Path("client/app.py").resolve()), default_timeout=60).run()
    assert not app.exception, app.exception
    assert len(app.tabs) >= 7
    assert not any(url in str(call) for call in calls.call_args_list)
    print("Offline workspace tabs", [tab.label for tab in app.tabs[:7]])
    for tab in app.tabs[:7]:
        if tab.label.startswith("06"):
            continue
        app.session_state["haz_main_tab"] = tab.label
        app.run()
        assert not app.exception, app.exception
        assert not any(url in str(call) for call in calls.call_args_list)
        print("Offline rerun", tab.label)
