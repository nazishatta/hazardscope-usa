"""Additive comparative API; original endpoints and lifespan are preserved."""
from contextlib import asynccontextmanager
from pathlib import Path
import os
import json
from datetime import datetime, timezone
import numpy as np
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from backend.main import app, lifespan as original_lifespan, EarthquakeRequest, score_one
from shared.features import FEATURE_NAMES, transform_features
from shared.inference_contracts import ActivationResponse, ComparativeResponse, LAYERS, ORDERING, SurfaceRequest, SurfaceResponse
from backend.model_artifacts import COMPARATIVE_SHA, SMOKE_FEATURES, artifact_identity, load_forest, validate_calibration

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = COMPARATIVE_SHA
CAUTION = 'Descriptive novelty relative to a historical reference; not earthquake risk, probability, or forecast. Models use different fitting periods.'

def load_comparative_forest():
    path = Path(os.getenv('HAZARDSCOPE_COMPARE_IF_PATH', ROOT/'artifacts/reference_v04_versioned/isolation_forest.joblib'))
    return load_forest(path, version='seismic-novelty-v0.4', dataset=SOURCE_SHA, reference_count=3266)


def load_autoencoder():
    path = Path(os.getenv('HAZARDSCOPE_AE_PATH', ROOT/'artifacts/autoencoder_v01/reference/portable_model.json'))
    raw = path.read_bytes()
    report_raw = path.with_name('evaluation_report.json').read_bytes()
    a = json.loads(raw)
    report = json.loads(report_raw)
    if (report['dataset_sha256'] != SOURCE_SHA or report['primary_seed'] != 42
            or report['model_version'] != a['model_version'] or a['model_version'] != 'seismic-autoencoder-v0.1'
            or a['features'] != FEATURE_NAMES or a['architecture'] != list(LAYERS) or a['activation'] != 'tanh'):
        raise ValueError('Unexpected autoencoder identity')
    if a['threshold'] != next(r['threshold'] for r in report['autoencoder_runs'] if r['seed']==42):
        raise ValueError('Threshold mismatch')
    for k in ('mean','scale','development_scores_sorted'):
        a[k] = np.asarray(a[k],dtype=float)
        if not np.isfinite(a[k]).all():
            raise ValueError('Nonfinite model parameters')
    if a['mean'].shape != (2,) or a['scale'].shape != (2,) or np.any(a['scale'] <= 0):
        raise ValueError('Invalid scaler')
    for name, shape in [('encoder.0',(8,2)),('encoder.2',(1,8)),('decoder.0',(8,1)),('decoder.2',(2,8))]:
        for suffix, expected in [('weight',shape),('bias',(shape[0],))]:
            k=name+'.'+suffix
            a['weights'][k]=np.asarray(a['weights'][k],dtype=np.float32)
            if a['weights'][k].shape != expected or not np.isfinite(a['weights'][k]).all():
                raise ValueError('Invalid neural weights')
    validate_calibration(a['development_scores_sorted'], a['threshold'], 3266)
    with np.errstate(over='raise', invalid='raise'):
        outputs = neural(a, SMOKE_FEATURES)
    if not all(np.isfinite(values).all() for values in outputs):
        raise ValueError('Autoencoder smoke inference failed')
    return {**a, **artifact_identity(raw, report_raw)}


def load_models():
    return load_comparative_forest(), load_autoencoder()


@asynccontextmanager
async def comparative_lifespan(application):
    async with original_lifespan(application):
        application.state.compare_models = None
        application.state.compare_error = None
        application.state.comparative_components = {}
        loaded = []
        for name, loader in [('isolation_forest', load_comparative_forest), ('autoencoder', load_autoencoder)]:
            try:
                loaded.append(loader())
                application.state.comparative_components[name] = 'ready'
            except Exception as exc:
                application.state.comparative_components[name] = 'unavailable'
                application.state.compare_error = f'Comparative models unavailable: {type(exc).__name__}; check local artifacts and metadata.'
        if len(loaded) == 2:
            application.state.compare_models = tuple(loaded)
        yield
        application.state.compare_models = None

app.router.lifespan_context=comparative_lifespan

def ready():
    models=getattr(app.state,'compare_models',None)
    if models is None: raise HTTPException(503,detail=getattr(app.state,'compare_error',None) or 'Comparative models unavailable')
    return models

def neural(a,x):
    z=((x-a['mean'])/a['scale']).astype(np.float32)
    w=a['weights']
    def layer(v,k): return v@w[k+'.weight'].T+w[k+'.bias']
    latent=layer(np.tanh(layer(z,'encoder.0')),'encoder.2')
    r=layer(np.tanh(layer(latent,'decoder.0')),'decoder.2')
    errors=(z-r)**2
    return errors.mean(axis=1),latent,r*a['scale']+a['mean'],errors

def describe(scores, ref, metadata):
    threshold = metadata['threshold']
    return {
        'scores': scores.tolist(),
        'percentiles': (100*np.searchsorted(ref, scores, side='right')/len(ref)).tolist(),
        'flagged': (scores >= threshold).tolist(),
        'threshold': float(threshold),
        'model_version': metadata['model_version'],
        'model_fingerprint': metadata['model_fingerprint'],
    }


@app.get('/models')
def models():
    b, a = ready()
    return {
        'status': 'ready', 'reference_region': 'california_bbox',
        'isolation_forest': b['metadata'],
        'autoencoder': {
            'model_version': a['model_version'], 'architecture': a['architecture'],
            'threshold': a['threshold'], 'model_fingerprint': a['model_fingerprint'], 'load_id': a['load_id'],
            'primary_seed': 42, 'fit_period': '2018–2021', 'reference_period': '2018–2022',
        },
        'pca': 'Historical comparison only', 'caution': CAUTION,
    }


def scope_warnings(magnitude: float, depth_km: float) -> list[str]:
    warnings = []
    if magnitude < 3.0:
        warnings.append('Magnitude below catalog selection minimum of 3.0.')
    if depth_km < 0:
        warnings.append('Negative depth is clipped to zero before model feature transformation.')
    return warnings


@app.post('/predict/compare', response_model=ComparativeResponse)
def compare(event: EarthquakeRequest):
    b, a = ready()
    x = transform_features([event.magnitude], [event.depth_km])
    scores, latent, reconstruction, errors = neural(a, x)
    score = float(scores[0])
    threshold = float(a['threshold'])
    ref = a['development_scores_sorted']
    return {
        'input': event.model_dump(),
        'isolation_forest': score_one(event, b),
        'autoencoder': {
            'model_version': a['model_version'], 'model_fingerprint': a['model_fingerprint'],
            'anomaly_score': score,
            'reference_score_percentile': round(100*float(np.searchsorted(ref, score, side='right'))/len(ref), 2),
            'classification': 'unusual_in_reference' if score >= threshold else 'within_reference_range',
            'threshold': threshold, 'latent_1': float(latent[0, 0]),
            'reconstructed_magnitude': float(reconstruction[0, 0]),
            'reconstructed_log_depth': float(reconstruction[0, 1]),
            'standardized_squared_errors': errors[0].tolist(),
        },
        'scope_warnings': scope_warnings(event.magnitude, event.depth_km),
        'caution': CAUTION,
    }


@app.post('/predict/surface', response_model=SurfaceResponse)
def surface(q: SurfaceRequest):
    b, a = ready()
    mag = np.linspace(q.magnitude_min, q.magnitude_max, q.resolution)
    depth = np.linspace(q.depth_min, q.depth_max, q.resolution)
    m, d = np.meshgrid(mag, depth)
    x = transform_features(m.ravel(), d.ravel())
    s = -b['model'].score_samples(b['scaler'].transform(x))
    ae, *_ = neural(a, x)
    return {
        'input': q.model_dump(), 'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'magnitude': mag.tolist(), 'depth_km': depth.tolist(),
        'shape': [q.resolution, q.resolution], 'ordering': ORDERING,
        'isolation_forest': describe(s, b['reference_scores_sorted'], b['metadata']),
        'autoencoder': describe(ae, a['development_scores_sorted'], a),
        'scope_warnings': scope_warnings(q.magnitude_min, q.depth_min),
        'caution': CAUTION+' Grid points are hypothetical inputs, not observed events.',
    }


@app.post('/predict/activations', response_model=ActivationResponse)
def activations(event: EarthquakeRequest):
    _, a = ready()
    x = transform_features([event.magnitude], [event.depth_km])
    z = ((x-a['mean'])/a['scale']).astype(np.float32)
    w = a['weights']
    keys = ['encoder.0','encoder.2','decoder.0','decoder.2']
    layers = [z]
    for j,k in enumerate(keys):
        v = layers[-1] @ w[k+'.weight'].T + w[k+'.bias']
        layers.append(np.tanh(v) if j in (0,2) else v)
    score, _, reconstruction, errors = neural(a,x)
    np.testing.assert_allclose(layers[-1]*a['scale']+a['mean'],reconstruction,rtol=1e-6,atol=1e-6)
    return {'model_version':a['model_version'],'model_fingerprint':a['model_fingerprint'],'threshold':a['threshold'],'seed':42,'input':event.model_dump(),
            'layers':[v[0].tolist() for v in layers],
            'weights':[w[k+'.weight'].tolist() for k in keys],
            'biases':[w[k+'.bias'].tolist() for k in keys],
            'score':float(score[0]),'reconstruction':reconstruction[0].tolist(),
            'errors':errors[0].tolist(),'scope_warnings':scope_warnings(event.magnitude, event.depth_km),'caution':CAUTION}


@app.get('/ready')
def full_readiness():
    legacy = getattr(app.state, 'artifact', None)
    components = {'legacy': 'ready' if legacy is not None else 'unavailable',
                  **getattr(app.state, 'comparative_components', {})}
    if legacy is None or getattr(app.state, 'compare_models', None) is None:
        detail = (getattr(app.state, 'loading_error', None) if legacy is None
                  else getattr(app.state, 'compare_error', None))
        return JSONResponse(status_code=503, content={'status': 'unavailable',
                            'detail': detail or 'Model unavailable', 'components': components})
    b, a = ready()
    return {'status': 'ready', 'legacy_model_version': legacy['metadata']['model_version'],
            'isolation_forest_version': b['metadata']['model_version'],
            'autoencoder_version': a['model_version'], 'components': components}
