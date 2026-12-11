"""Additive comparative API; original endpoints and lifespan are preserved."""
from contextlib import asynccontextmanager
from pathlib import Path
import os, json, hashlib
import joblib
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from backend.main import app, lifespan as original_lifespan, EarthquakeRequest, score_one
from shared.features import FEATURE_NAMES, transform_features

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = 'd71210cfa4efda3f9e91cab7d75a1e3091113fb245d7b9c738d9eeb391e31797'
CAUTION = 'Descriptive novelty relative to a historical reference; not earthquake risk, probability, or forecast. Models use different fitting periods.'

def load_models():
    ip = Path(os.getenv('HAZARDSCOPE_COMPARE_IF_PATH', ROOT/'artifacts/reference_v04_versioned/isolation_forest.joblib'))
    ap = Path(os.getenv('HAZARDSCOPE_AE_PATH', ROOT/'artifacts/autoencoder_v01/reference/portable_model.json'))
    # Only locally generated trusted joblib artifacts are supported.
    b = joblib.load(ip)
    meta = b['metadata']
    if meta['training_data_sha256'] != SOURCE_SHA or meta['model_version'] != 'seismic-novelty-v0.4' or meta['features'] != FEATURE_NAMES or meta['reference_region'] != 'california_bbox':
        raise ValueError('Unexpected Isolation Forest identity')
    a = json.loads(ap.read_text())
    report = json.loads((ap.parent/'evaluation_report.json').read_text())
    if report['dataset_sha256'] != SOURCE_SHA or report['primary_seed'] != 42 or report['model_version'] != a['model_version'] or a['model_version'] != 'seismic-autoencoder-v0.1' or a['features'] != FEATURE_NAMES or a['architecture'] != [2,8,1,8,2] or a['activation'] != 'tanh':
        raise ValueError('Unexpected autoencoder identity')
    if a['threshold'] != next(r['threshold'] for r in report['autoencoder_runs'] if r['seed']==42):
        raise ValueError('Threshold mismatch')
    for k in ('mean','scale','development_scores_sorted'):
        a[k] = np.asarray(a[k],dtype=float)
        if not np.isfinite(a[k]).all(): raise ValueError('Nonfinite model parameters')
    if a['mean'].shape != (2,) or a['scale'].shape != (2,) or np.any(a['scale']<=0): raise ValueError('Invalid scaler')
    for name, shape in [('encoder.0',(8,2)),('encoder.2',(1,8)),('decoder.0',(8,1)),('decoder.2',(2,8))]:
        for suffix, expected in [('weight',shape),('bias',(shape[0],))]:
            k=name+'.'+suffix
            a['weights'][k]=np.asarray(a['weights'][k],dtype=np.float32)
            if a['weights'][k].shape!=expected or not np.isfinite(a['weights'][k]).all(): raise ValueError('Invalid neural weights')
    for ref,threshold in [(a['development_scores_sorted'],a['threshold']),(b['reference_scores_sorted'],meta['threshold'])]:
        ref=np.asarray(ref)
        if ref.shape!=(3266,) or not np.isfinite(ref).all() or np.any(np.diff(ref)<0) or not np.isclose(np.quantile(ref,.95),threshold,rtol=1e-6,atol=1e-7): raise ValueError('Invalid reference scores')
    return b,a

@asynccontextmanager
async def comparative_lifespan(application):
    async with original_lifespan(application):
        application.state.compare_models=None
        application.state.compare_error=None
        try:
            application.state.compare_models=load_models()
        except Exception as exc:
            application.state.compare_error=f'Comparative models unavailable: {type(exc).__name__}; check local artifacts and metadata.'
        yield
        application.state.compare_models=None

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

def describe(scores, ref, threshold):
    return {'scores':scores.tolist(),'percentiles':(100*np.searchsorted(ref,scores,side='right')/len(ref)).tolist(),'flagged':(scores>=threshold).tolist(),'threshold':float(threshold)}

@app.get('/models')
def models():
    b,a=ready()
    return {'status':'ready','reference_region':'california_bbox','isolation_forest':b['metadata'],'autoencoder':{'model_version':a['model_version'],'architecture':a['architecture'],'threshold':a['threshold'],'primary_seed':42,'fit_period':'2018–2021','reference_period':'2018–2022'},'pca':'Historical comparison only','caution':CAUTION}

def scope_warnings(magnitude: float, depth_km: float) -> list[str]:
    warnings = []
    if magnitude < 3.0:
        warnings.append('Magnitude below catalog selection minimum of 3.0.')
    if depth_km < 0:
        warnings.append('Negative depth is clipped to zero before model feature transformation.')
    return warnings


@app.post('/predict/compare')
def compare(event:EarthquakeRequest):
    b,a=ready()
    x=transform_features([event.magnitude],[event.depth_km])
    s,l,r,e=neural(a,x)
    score=float(s[0]); threshold=float(a['threshold'])
    return {'isolation_forest':score_one(event,b),'autoencoder':{'model_version':a['model_version'],'anomaly_score':score,'reference_score_percentile':round(100*float(np.searchsorted(a['development_scores_sorted'],score,side='right'))/len(a['development_scores_sorted']),2),'classification':'unusual_in_reference' if score>=threshold else 'within_reference_range','threshold':threshold,'latent_1':float(l[0,0]),'reconstructed_magnitude':float(r[0,0]),'reconstructed_log_depth':float(r[0,1]),'standardized_squared_errors':e[0].tolist()},'scope_warnings':scope_warnings(event.magnitude, event.depth_km),'caution':CAUTION}

class SurfaceRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    magnitude_min:float=Field(default=3,ge=-2,le=10)
    magnitude_max:float=Field(default=7,ge=-2,le=10)
    depth_min:float=Field(default=0,ge=-20,le=750)
    depth_max:float=Field(default=40,ge=-20,le=750)
    resolution:int=Field(default=35,ge=5,le=60)
    reference_region:str=Field(default='california_bbox',pattern='^california_bbox$')
    @model_validator(mode='after')
    def bounds(self):
        if self.magnitude_min>=self.magnitude_max or self.depth_min>=self.depth_max: raise ValueError('Minimum must be smaller than maximum')
        return self

@app.post('/predict/surface')
def surface(q:SurfaceRequest):
    b,a=ready()
    mag=np.linspace(q.magnitude_min,q.magnitude_max,q.resolution); depth=np.linspace(q.depth_min,q.depth_max,q.resolution)
    m,d=np.meshgrid(mag,depth)
    x=transform_features(m.ravel(),d.ravel())
    s=-b['model'].score_samples(b['scaler'].transform(x)); ae,*_=neural(a,x)
    return {'magnitude':mag.tolist(),'depth_km':depth.tolist(),'shape':[q.resolution,q.resolution],'ordering':'depth rows, magnitude columns; flattened row-major','isolation_forest':describe(s,b['reference_scores_sorted'],b['metadata']['threshold']),'autoencoder':describe(ae,a['development_scores_sorted'],a['threshold']),'scope_warnings':scope_warnings(q.magnitude_min, q.depth_min),'caution':CAUTION+' Grid points are hypothetical inputs, not observed events.'}


@app.post('/predict/activations')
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
    score, latent, reconstruction, errors = neural(a,x)
    np.testing.assert_allclose(layers[-1]*a['scale']+a['mean'],reconstruction,rtol=1e-6,atol=1e-6)
    return {'model_version':a['model_version'],'seed':42,'input':event.model_dump(),
            'layers':[v[0].tolist() for v in layers],
            'weights':[w[k+'.weight'].tolist() for k in keys],
            'biases':[w[k+'.bias'].tolist() for k in keys],
            'score':float(score[0]),'reconstruction':reconstruction[0].tolist(),
            'errors':errors[0].tolist(),'scope_warnings':scope_warnings(event.magnitude, event.depth_km),'caution':CAUTION}


@app.get('/ready')
def full_readiness():
    from backend.main import get_bundle
    legacy = get_bundle()
    b, a = ready()
    return {'status': 'ready', 'legacy_model_version': legacy['metadata']['model_version'],
            'isolation_forest_version': b['metadata']['model_version'],
            'autoencoder_version': a['model_version']}
