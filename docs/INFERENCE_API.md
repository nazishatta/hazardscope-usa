# Seismic inference API

Start the unified FastAPI server with the [local setup commands](../README.md#run-locally). The local API is at `http://127.0.0.1:8000`. The running server publishes schemas at `/openapi.json` and an interactive reference at `/docs`. The [shared contracts](../shared/inference_contracts.py) also enforce cross-field consistency in Python, including checks that OpenAPI alone cannot express.

## Endpoints

| Method and route | Contract |
|---|---|
| `GET /health` | Reports legacy Isolation Forest readiness and version. |
| `GET /ready` | Reports readiness of the legacy forest, comparative forest and autoencoder. Returns HTTP 503 with component status when any required model is unavailable. |
| `GET /model-info` | Returns legacy model identity, reference, training-data hash, feature names and cutoff metadata. |
| `GET /models` | Returns comparative forest and autoencoder identity and metadata. PCA is available as a historical comparison in the dashboard. |
| `POST /predict` | Scores one input with the legacy forest. Returns the submitted measurements, model identity, anomaly score, empirical reference percentile, classification and interpretation metadata. |
| `POST /predict-batch` | Accepts an object with an `events` array of 1–500 inputs. Returns `results` in input order and `count`. |
| `POST /predict/compare` | Echoes the input and returns both comparative results. The autoencoder adds its latent value, reconstructed magnitude and log depth, and two standardized squared feature errors. |
| `POST /predict/surface` | Returns hypothetical magnitude and depth axes, grid shape, UTC generation time, and scores, percentiles and flag arrays for both comparative models. Arrays are flattened row-major, with depth as rows and magnitude as columns. |
| `POST /predict/activations` | Echoes the input and returns the seed-42 autoencoder forward pass, layer widths `[2, 8, 1, 8, 2]`, weights, biases, reconstruction, score and two standardized squared feature errors. |

Event requests take finite `magnitude` from −2 to 10 and `depth_km` from −20 to 750, inclusive, plus `reference_region: "california_bbox"`. An optional `event_id` of up to 100 characters is echoed. The API does not look it up. Surface requests accept the same numeric bounds for each axis, strict minimum-before-maximum ordering and integer resolution 5–60. Defaults are magnitude 3–7, depth 0–40 km and 35 samples per axis. The Streamlit control defaults to 30. The supported input domain extends beyond the selected catalog population. Comparative responses include scope warnings for magnitudes below 3 or negative depths. Negative reported depths remain unchanged in request echoes and source records. Model feature preprocessing clips negative depths to zero before applying the log transform.

A result is `unusual_in_reference` at or above its model's cutoff. The percentile is an empirical rank against development scores. Autoencoder comparison and activation contracts check that the nonnegative reconstruction MSE matches the mean of the two finite, nonnegative squared feature errors within a float32 rounding tolerance. Scores, classes and surfaces describe historical-reference novelty. They do not quantify earthquake risk or forecast skill.

## Readiness, correlation and errors

The server checks model metadata, calibration and artifact integrity when loading. Startup smoke inference samples selected inputs and provides a limited readiness safeguard. It does not validate the complete input domain. Each model fingerprint is a SHA-256 digest derived from the loaded artifact bytes and associated metadata where applicable. A separate `load_id` in model metadata identifies that loading instance. Newly generated artifact bytes can yield different fingerprints.

Streamlit correlates a result by matching the echoed event or grid settings and the producing model's version, fingerprint and threshold against the submitted request and current metadata. There is no separate request correlation ID in the inference response. On relevant reruns, Streamlit checks the endpoint URL, current inputs and model identity, including the load ID. A changed signature, unavailable backend or rejected response clears the affected live result and download. An idle tab may show its previous render until it reruns. Historical comparative views use checked local diagnostics. Legacy historical plots require the matching backend model for their integrity check.

Invalid request bodies return HTTP 422 with validation locations, messages and types. Rejected input values and exception objects are omitted from those errors. Unavailable models return HTTP 503 with concise readiness details. Streamlit shows a readable failure message for unavailable or invalid responses.

## Verified example

Score the default hypothetical measurements with the legacy forest.

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data '{"magnitude":5.35,"depth_km":30.63,"reference_region":"california_bbox"}'
```

HTTP 200 from the rebuilt local snapshot. The fingerprint shown belongs to that build.

```json
{
  "model_version": "seismic-novelty-v0.1",
  "model_fingerprint": "5693cff26eed0760a20518c83b8d75f0b2c67a0de627228622f51632a9399cff",
  "threshold": 0.6092261220753782,
  "anomaly_score": 0.7587771030789037,
  "reference_score_percentile": 99.97,
  "classification": "unusual_in_reference",
  "event_id": null,
  "reference_region": "california_bbox",
  "magnitude": 5.35,
  "depth_km": 30.63,
  "score_direction": "higher_is_more_unusual",
  "threshold_method": "95th percentile of reference training scores",
  "interpretation_caution": "A model score is not an earthquake forecast, hazard probability, event likelihood, or safety assessment.",
  "observed_or_hypothetical": "hypothetical_input"
}
```
