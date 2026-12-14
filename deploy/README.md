# HazardScope USA deployment review

Base commit `160383463fa89d24fce803d16278a2e25dc3647f`. Review and deploy from
`deployment/community-render` only. No production verification has occurred.

## Release integrity and local use

The 12 files under `deploy/snapshot/` are byte copies from the existing local
reference outputs listed in `ml/build_all.py`. See `manifest.json` for every
relative path, byte count and SHA-256. Total size is 7,513,928 bytes. Only the
two named joblib files were explicitly added despite the ignore pattern.
The unversioned v04 experiment, duplicate timestamped neural run, local caches,
virtual environments and credentials are excluded. Git preserves snapshot bytes.

Review the source commit and manifest independently before trusting pickle-based
joblib files. The manifest detects corruption but cannot authenticate a malicious
change to both code and data. There is no independent signed training attestation.
Never use uploaded or downloaded replacement joblibs. Use a clean checkout.
`python deploy/snapshot.py` verifies and installs the set into ignored
`artifacts/` before server startup. Existing sets must match exactly for this
command. A partial or changed set stops installation. Use a new checkout to recover.
Normal local entrypoints without HAZARDSCOPE_SNAPSHOT retain their existing behavior.
Keep any offline rebuilding in a separate checkout using the original instructions
and Python 3.11 training environment with torch 2.2.2. No cloud build runs training.

For a local or Linux x86-64 rehearsal from the repository root with Python 3.13:

```sh
python3.13 -m venv .venv-server
python3.13 -m venv .venv-client
python3.13 -m venv .venv-dev
.venv-server/bin/python -m pip install -r server/requirements.txt
.venv-client/bin/python -m pip install -r client/requirements.txt
.venv-dev/bin/python -m pip install -r requirements-dev.txt
.venv-dev/bin/python deploy/snapshot.py
.venv-dev/bin/python -m pytest -q
.venv-client/bin/python deploy/smoke.py .venv-server/bin/python
```

Leave loopback port 18761 free. Smoke testing starts and stops its own server.
The lock file is a local environment record. The cloud services use separate direct
pins and may resolve newer transitive packages. Recheck clean installs on updates.

## Render

1. After review only, push the reviewed branch with
   `git push -u origin deployment/community-render`. Check that the intended
   commit and both binaries are present. Keep main unchanged.
2. In Render select New → Web Service, connect the repository and choose
   `deployment/community-render`. Use Python 3, leave Root Directory empty,
   select Free, choose the service name `hazardscope-usa-api` or an available
   name and disable automatic deploys. Use a free workspace with no paid
   overages or payment method. Stop if any charge is required.
3. Copy build and start commands below. Set Health Check Path to `/ready`.
   Set PYTHON_VERSION to `3.13.15` and OPENBLAS_NUM_THREADS, OMP_NUM_THREADS
   and MKL_NUM_THREADS each to `1`. Render supplies PORT. Leave model path
   overrides unset. No API credentials or persistent disk are required.
   The equivalent Blueprint is in `render.yaml`. Use only one setup method.
4. Deploy and check logs for the selected Python patch and successful model
   startup. Copy the actual HTTPS origin. Wait for HTTP 200 and ready status on
   `/ready`, then verify `/health`, `/model-info` and `/models`. A redirect,
   loading page or healthy legacy model alone is insufficient.

Build command

```sh
python -m pip install -r server/requirements.txt && python -m pip check
```

Start command

```sh
python deploy/snapshot.py && python -m uvicorn server.main:app --host 0.0.0.0 --port "$PORT" --workers 1 --limit-concurrency 12 --no-access-log
```

## Streamlit Community Cloud

Select Create app → Deploy a public app from GitHub. Choose this repository,
branch `deployment/community-render` and main file `client/app.py`. In Advanced
settings choose Python 3.13. Paste the following top-level TOML into Secrets,
replacing both example origins with the same verified Render HTTPS origin.
Use no endpoint suffix, credentials, query or trailing slash.

```toml
HAZARDSCOPE_SNAPSHOT = "1"
API_URL = "https://YOUR-SERVICE.onrender.com"
COMPARATIVE_API_URL = "https://YOUR-SERVICE.onrender.com"
```

Deploy and check build logs for `client/requirements.txt` and Pydantic 2.14.4.
The wrapper runs root app.py with the repository on the import path.
The root requirements file delegates to client requirements. Root .streamlit/config.toml
retains the theme and headless setting. The comparative URL falls back to API_URL,
which defaults locally to loopback. Never commit secrets.toml. Freeze the reviewed
branch while testing because Streamlit can redeploy on push.

## Public acceptance gate

- Run `python tests/test_http_week12.py --base-url https://YOUR-SERVICE.onrender.com`
  from a client environment after readiness. Expect seven passes. Compare the
  model fingerprints below against /model-info and /models. Load IDs can change.
- Open the public frontend in a fresh private window. Verify all seven workspaces,
  real provider fetches, maps, DBSCAN, wind and earthquake animations, charts,
  history, downloads and methods. Compare against the recorded demonstration.
  External providers, Census files and map tiles require independent network access.
- Exercise legacy prediction, comparative prediction, neural activations and
  surface generation for California. Check versions, thresholds, sample scores,
  archived counts, all five training seeds and PCA. Verify stale output clears
  after changing inputs. Record commit, URLs, UTC time, screenshots and memory.
- Repeat after 15+ minutes idle. During an outage verify the six other workspaces
  and comparative historical data. Legacy history requires matching live model
  metadata. Retry after /ready recovers. Check invalid input returns 422.
- Stop on mismatches, missing data, out-of-memory events or unacceptable latency.
  Suspend the test service and take the frontend offline if necessary. Restore
  only a previously accepted revision. Do not merge until review and acceptance.

## Reference evidence

Both committed USGS CSV hashes match the source metadata and model constants.
The original catalog contains 4,021 records. The cleaned catalog contains 4,019.
Both have 753 holdout events. Replaying all events locally gave zero flag changes.
Maximum absolute score differences from CSV were 5.56e-17 or less for the forests
and 4.04e-6 or less for portable neural inference. Stored outputs are untouched.

| Model | Threshold | Holdout flagged | API fingerprint |
|---|---:|---:|---|
| Legacy v0.1 | 0.6092261220753782 | 82 | 4a984e50323888bdf81f7ddd08f0936479c2d3dd963d2de4780dd6cd5e5d61d6 |
| Comparative v0.4 | 0.6075372471548581 | 85 | 6e591e58758008e16a85f6647fe50f7c94ae8399ee9414ac779c3646d18aa898 |
| PCA historical | 1.9794515371322632 | 58 | Offline only |
| Autoencoder v0.1 seed 42 | 2.0773540139198303 | 64 | 09f93108aafb97ee669621adebdee3a3316c9deca8ee8f055c88a0aa90943a95 |

These are descriptive novelty results. No threshold, fitting protocol, historical
classification or scientific interpretation was changed.

## Local test results and remaining risks

- macOS Python 3.13.15, separate clean server and client installs and dependency
  checks passed. Linux x86-64 manylinux 2.36 CPython 3.13 wheel-only resolution
  passed for the combined direct pins (50 packages). No Linux host or container
  runtime was available. Native imports and runtime behavior on Linux remain open.
- Regression suite passed 144 tests, including two snapshot tests. The 48 warnings
  concern Starlette TestClient/httpx and Streamlit/NumPy timedelta deprecations.
  The initial sandbox denied local binding and the first AppTest path was relative
  to the test file. With approved loopback binding and an absolute app path the
  complete smoke run passed, including 7 HTTP checks, readiness, history,
  434 training rows, compare, activations, 60×60 surface and 500-event batch.
  Offline AppTest reran six non-ML workspaces with HTTP mocked unavailable.
  Browser rendering, actual upstream fetches and cloud integration remain untested.
- Local readiness took 42.31 seconds on first successful bind and 3.84 seconds
  on repeat. One local run measured 191,733,760 bytes peak child RSS including
  the server (about 183 MiB). This is a sequential estimate. Render Free has
  [512 MB and 0.1 CPU](https://render.com/docs/compute-plans). Verify actual
  Linux memory and CPU under expected traffic. One worker, single-threaded
  numerical libraries and Uvicorn's 12-connection/task limit reduce exposure.
  Overload can return 503, including on readiness probes.
- [Free service limits](https://render.com/docs/free) include 750 shared hours
  per month, build and bandwidth allowances, and sleep after 15 idle minutes.
  Waking can take about a minute. Existing connect timeout is 3 seconds.
  Legacy metadata/prediction read limits are 6/15 seconds, comparative 8/30.
  First requests may fail. Open /ready before a demo and retry after wake-up.
- Public inference and API docs are unauthenticated. There is no per-user quota
  or application body-size cap. The batch endpoint scores up to 500 events
  sequentially and can exhaust CPU. The concurrency limit is not rate limiting.
  Keep inputs non-sensitive, monitor public use, disable service if abused and
  reassess access controls before broad promotion. Uvicorn access logging is
  disabled. Platform logs may still retain request metadata.
- Consult [Render Blueprint settings](https://render.com/docs/blueprint-spec),
  [Python versions](https://render.com/docs/python-version) and
  [Streamlit dependency precedence](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
  when reviewing the platform configuration. Dashboard validation is outstanding.
