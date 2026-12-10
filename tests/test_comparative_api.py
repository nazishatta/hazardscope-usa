"""Integration tests using locally rebuilt reference artifacts (not accuracy tests).
Run separately: python -m pytest tests/test_comparative_api.py -q
"""
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

PAYLOAD = {'magnitude': 5.35, 'depth_km': 30.63, 'reference_region': 'california_bbox'}

@pytest.fixture(scope='module')
def client():
    # Current comparative module extends the legacy app in place. Restore its
    # router after this suite so legacy tests do not inherit comparative startup.
    from backend.main import app
    routes = list(app.router.routes)
    lifespan = app.router.lifespan_context
    schema = app.openapi_schema
    try:
        from backend import comparative
        with TestClient(comparative.app) as c:
            yield c
    finally:
        app.router.routes[:] = routes
        app.router.lifespan_context = lifespan
        app.openapi_schema = schema


def request(client, method, path, payload=None, status=200):
    r = client.request(method, path, json=payload)
    assert r.status_code == status, f'{path}: {r.status_code}: {r.text[:500]}'
    return r.json()


def test_comparative_readiness(client):
    d = request(client, 'GET', '/models')
    assert d['status'] == 'ready'
    assert d['isolation_forest']['model_version'] == 'seismic-novelty-v0.4'
    assert d['autoencoder']['model_version'] == 'seismic-autoencoder-v0.1'
    assert d['autoencoder']['architecture'] == [2,8,1,8,2]
    assert d['autoencoder']['primary_seed'] == 42
    assert request(client, 'GET', '/health')['status'] == 'ready'


@pytest.mark.parametrize('magnitude,depth', [(5.35,30.63),(3.0,0.0),(4.1,12.0),(-2,-20),(10,750)])
def test_prediction_and_activation_consistency(client,magnitude,depth):
    p = dict(PAYLOAD,magnitude=magnitude,depth_km=depth)
    d = request(client,'POST','/predict/compare',p)
    a = request(client,'POST','/predict/activations',p)
    ae = d['autoencoder']
    assert [len(v) for v in a['layers']] == [2,8,1,8,2]
    assert [np.shape(w) for w in a['weights']] == [(8,2),(1,8),(8,1),(2,8)]
    assert [len(b) for b in a['biases']] == [8,1,8,2]
    v = np.asarray(a['layers'][0],dtype=np.float64)
    for i,(w,b) in enumerate(zip(a['weights'],a['biases'])):
        v = np.asarray(w) @ v + np.asarray(b)
        if i in (0,2): v = np.tanh(v)
        np.testing.assert_allclose(v,a['layers'][i+1],rtol=1e-5,atol=1e-5)
    errors = (np.asarray(a['layers'][0])-np.asarray(a['layers'][-1]))**2
    np.testing.assert_allclose(errors,a['errors'],rtol=1e-5,atol=1e-5)
    assert a['score'] == pytest.approx(float(errors.mean()),rel=1e-5,abs=1e-5)
    assert a['score'] == pytest.approx(ae['anomaly_score'],rel=1e-6)
    assert a['layers'][2][0] == pytest.approx(ae['latent_1'],abs=1e-6)
    np.testing.assert_allclose(a['reconstruction'],[ae['reconstructed_magnitude'],ae['reconstructed_log_depth']],rtol=1e-6,atol=1e-6)
    for model in ('isolation_forest','autoencoder'):
        r=d[model]
        assert math.isfinite(r['anomaly_score'])
        assert 0 <= r['reference_score_percentile'] <= 100
        assert r['classification'] == ('unusual_in_reference' if r['anomaly_score']>=r['threshold'] else 'within_reference_range')
    if magnitude < 3: assert any('Magnitude' in w for w in d['scope_warnings'])
    if depth < 0: assert any('Negative depth' in w for w in d['scope_warnings'])


def test_frozen_reference_example(client):
    d=request(client,'POST','/predict/compare',PAYLOAD)
    assert d['isolation_forest']['anomaly_score'] == pytest.approx(.7594630763914082,abs=1e-6)
    assert d['autoencoder']['anomaly_score'] == pytest.approx(13.381057739257812,abs=1e-4)
    assert d['autoencoder']['latent_1'] == pytest.approx(-.138968825340271,abs=1e-5)


@pytest.mark.parametrize('resolution',[5,10,60])
def test_surface_consistency(client,resolution):
    d=request(client,'POST','/predict/surface',{'resolution':resolution})
    assert d['shape']==[resolution,resolution]
    assert len(d['magnitude'])==len(d['depth_km'])==resolution
    assert d['ordering']=='depth rows, magnitude columns; flattened row-major'
    for key in ('isolation_forest','autoencoder'):
        m=d[key]; s=np.asarray(m['scores']); p=np.asarray(m['percentiles'])
        assert s.shape==p.shape==(resolution**2,)
        assert np.isfinite(s).all() and np.isfinite(p).all()
        assert ((p>=0)&(p<=100)).all()
        np.testing.assert_array_equal(m['flagged'],s>=m['threshold'])
    for row,col in [(0,0),(resolution-1,resolution-1),(resolution//2,1)]:
        event=dict(PAYLOAD,magnitude=d['magnitude'][col],depth_km=d['depth_km'][row])
        p=request(client,'POST','/predict/compare',event)
        for key in ('isolation_forest','autoencoder'):
            assert d[key]['scores'][row*resolution+col]==pytest.approx(p[key]['anomaly_score'],rel=1e-5,abs=1e-5)


@pytest.mark.parametrize('path',['/predict/compare','/predict/activations'])
@pytest.mark.parametrize('patch',[{'magnitude':99},{'depth_km':751},{'reference_region':'alaska'},{'extra':True},{'magnitude':'bad'},{'depth_km':None}])
def test_invalid_event(client,path,patch):
    request(client,'POST',path,dict(PAYLOAD,**patch),422)


@pytest.mark.parametrize('payload',[{'resolution':4},{'resolution':61},{'magnitude_min':7,'magnitude_max':3},{'depth_min':40,'depth_max':0},{'reference_region':'alaska'},{'extra':1}])
def test_invalid_surface(client,payload):
    request(client,'POST','/predict/surface',payload,422)


def test_missing_comparative_artifact(tmp_path):
    # Isolate startup from the existing app and running servers.
    env=dict(os.environ,HAZARDSCOPE_COMPARE_IF_PATH=str(tmp_path/'missing.joblib'),HAZARDSCOPE_AE_PATH=str(tmp_path/'missing.json'))
    code='''from fastapi.testclient import TestClient
from backend.comparative import app
with TestClient(app) as c:
    for method,path,payload in [('GET','/models',None),('POST','/predict/compare',{'magnitude':4,'depth_km':10,'reference_region':'california_bbox'}),('POST','/predict/surface',{}),('POST','/predict/activations',{'magnitude':4,'depth_km':10,'reference_region':'california_bbox'})]:
        r=c.request(method,path,json=payload)
        assert r.status_code==503,(path,r.status_code,r.text)
        assert isinstance(r.json()['detail'],str)
'''
    result=subprocess.run([sys.executable,'-c',code],cwd=Path(__file__).resolve().parents[1],env=env,capture_output=True,text=True,timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
