"""Deterministic regressions for the approved API and dashboard resilience findings."""
import copy
import json
from pathlib import Path
import shutil

from fastapi import FastAPI
from fastapi.testclient import TestClient
import joblib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / 'artifacts/isolation_forest.joblib'
FOREST = ROOT / 'artifacts/reference_v04_versioned/isolation_forest.joblib'
AUTOENCODER = ROOT / 'artifacts/autoencoder_v01/reference/portable_model.json'
EVENT = {'magnitude': 5.35, 'depth_km': 30.63, 'reference_region': 'california_bbox', 'event_id': None}


@pytest.fixture
def api(monkeypatch):
    from backend import main, comparative

    app = FastAPI(lifespan=comparative.comparative_lifespan)
    monkeypatch.setattr(main, 'app', app)
    monkeypatch.setattr(comparative, 'app', app)
    app.add_exception_handler(main.RequestValidationError, main.request_validation_error)
    for path, handler in {
        '/health': main.health, '/model-info': main.model_info,
        '/ready': comparative.full_readiness, '/models': comparative.models,
    }.items():
        app.get(path)(handler)
    for path, handler in {
        '/predict': main.predict, '/predict-batch': main.predict_batch,
        '/predict/compare': comparative.compare, '/predict/surface': comparative.surface,
        '/predict/activations': comparative.activations,
    }.items():
        app.post(path)(handler)
    return app


RAW_ROUTES = [
    ('/predict', 'V055'),
    ('/predict-batch', 'V060'),
    ('/predict/compare', 'V065'),
    ('/predict/surface', 'V070'),
    ('/predict/activations', 'V075'),
]
RAW_LITERALS = ['NaN', 'Infinity', '-Infinity', '1e999']


@pytest.mark.parametrize('path,literal', [(path, literal) for path, _ in RAW_ROUTES for literal in RAW_LITERALS],
                         ids=[f'V{int(first[1:]) + offset:03d}' for _, first in RAW_ROUTES
                              for offset in range(len(RAW_LITERALS))])
def test_raw_nonfinite_rejected(api, path, literal):
    payload = dict(EVENT, magnitude='RAW')
    if path == '/predict-batch':
        payload = {'events': [payload]}
    if path == '/predict/surface':
        payload = {'magnitude_min': 'RAW'}
    with TestClient(api) as client:
        result = client.post(path, content=json.dumps(payload).replace('"RAW"', literal),
                             headers={'Content-Type': 'application/json'})
    assert result.status_code == 422
    assert result.json()['detail'][0]['loc'][0] == 'body'


def test_validation_detail_serializes_overflow_independently(api):
    """I01, reproducing the original failure with exceptions enabled in TestClient."""
    with TestClient(api, raise_server_exceptions=True) as client:
        response = client.post('/predict', content='{"magnitude":1e999,"depth_km":0,"reference_region":"california_bbox"}',
                               headers={'Content-Type': 'application/json'})
    assert response.status_code == 422
    assert response.json()['detail'][0]['type'] == 'finite_number'


@pytest.mark.parametrize('case', ['F03', 'F04', 'F06', 'I02'])
def test_invalid_forest_rejected_before_readiness(api, tmp_path, monkeypatch, case):
    comparative = case == 'F06'
    bundle = joblib.load(FOREST if comparative else LEGACY)
    if case == 'F04':
        bundle['metadata'].update(training_data_sha256='0' * 64, features=['fictional'], threshold=0.0)
    else:
        bundle['scaler'] = None
    fixture = tmp_path / 'fixture.joblib'
    joblib.dump(bundle, fixture)
    monkeypatch.setenv('HAZARDSCOPE_COMPARE_IF_PATH' if comparative else 'HAZARDSCOPE_MODEL_PATH', str(fixture))
    with TestClient(api) as client:
        readiness = client.get('/ready')
        assert readiness.status_code == 503
        assert readiness.json()['components'] == {
            'legacy': 'ready' if comparative else 'unavailable',
            'isolation_forest': 'unavailable' if comparative else 'ready',
            'autoencoder': 'ready',
        }
        assert client.get('/health').status_code == (200 if comparative else 503)
        assert client.post('/predict', json=EVENT).status_code == (200 if comparative else 503)
        assert client.post('/predict/compare', json=EVENT).status_code == (503 if comparative else 200)
        assert str(fixture) not in readiness.text


@pytest.mark.parametrize('defect', ['calibration', 'finite_smoke'])
def test_autoencoder_validation_rejects_bad_disposable_bundle(api, tmp_path, monkeypatch, defect):
    shutil.copy2(AUTOENCODER.with_name('evaluation_report.json'), tmp_path)
    data = json.loads(AUTOENCODER.read_text())
    if defect == 'calibration':
        data['development_scores_sorted'].reverse()
    else:
        data['scale'][0] = 1e-300
    path = tmp_path / AUTOENCODER.name
    path.write_text(json.dumps(data))
    monkeypatch.setenv('HAZARDSCOPE_AE_PATH', str(path))
    with TestClient(api) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/ready').json()['components']['autoencoder'] == 'unavailable'
        assert client.post('/predict/activations', json=EVENT).status_code == 503


def test_same_version_weight_change_has_distinct_fingerprint(api, tmp_path, monkeypatch):
    with TestClient(api) as client:
        first = client.get('/models').json()
        first_grid = client.post('/predict/surface', json={'resolution': 5}).json()
    shutil.copy2(AUTOENCODER.with_name('evaluation_report.json'), tmp_path)
    artifact = json.loads(AUTOENCODER.read_text())
    artifact['weights']['encoder.0.weight'][0][0] += 0.4
    path = tmp_path / AUTOENCODER.name
    path.write_text(json.dumps(artifact))
    monkeypatch.setenv('HAZARDSCOPE_AE_PATH', str(path))
    with TestClient(api) as client:
        second = client.get('/models').json()
        second_grid = client.post('/predict/surface', json={'resolution': 5}).json()
    a, b = first['autoencoder'], second['autoencoder']
    assert a['model_version'] == b['model_version'] and a['threshold'] == b['threshold']
    assert a['model_fingerprint'] != b['model_fingerprint']
    assert a['load_id'] != b['load_id']
    assert second_grid['autoencoder']['model_fingerprint'] == b['model_fingerprint']
    assert first_grid['autoencoder']['scores'] != second_grid['autoencoder']['scores']
    with TestClient(api) as client:
        restarted = client.get('/models').json()['autoencoder']
    assert restarted['model_fingerprint'] == b['model_fingerprint']
    assert restarted['load_id'] != b['load_id']


UI_FIXTURE = """
import pandas as pd
import streamlit as st
from src import ml_comparative_dashboard as comparative, ml_intelligence as legacy
section = st.session_state['fixture_section']
d = pd.DataFrame({'id': ['event-a', 'event-b'], 'magnitude': [5.35, 4.0], 'depth_km': [30.63, -1.0],
                  'flagged': [True, False], 'pca_flagged': [True, False], 'ae_flagged_42': [True, False],
                  'anomaly_score': [0.6, 0.3], 'pca_score': [1.0, 0.5], 'ae_score_42': [2.0, 1.0],
                  'pattern': ['all', 'none'], 'votes': [3, 0], 'source_url': ['', ''],
                  'time': pd.to_datetime(['2024-01-01', '2024-01-02'], utc=True),
                  'lat': [35., 36.], 'lon': [-120., -121.]})
if section == 'legacy':
    legacy.render_section()
elif section == 'comparison':
    comparative.analyzer(d)
elif section == 'activation':
    comparative.activation_lab(d)
else:
    report = {'pca': {'threshold': 0.9}, 'autoencoder_runs':
              [{'seed': 42, 'threshold': 2.0, 'holdout_flag_rate': 0.5, 'holdout_flagged': 1}]}
    comparative.reliability(d, report)
"""


@pytest.fixture
def ui(api, monkeypatch):
    import requests
    from src import ml_comparative_dashboard as comparative, ml_intelligence as legacy

    with TestClient(api) as client:
        responses = {path: client.get(path).json() for path in ('/models', '/model-info', '/health')}
        for path in ('/predict', '/predict/compare', '/predict/activations', '/predict/surface'):
            responses[path] = client.post(path, json={'resolution': 30} if path.endswith('surface') else EVENT).json()
        responses['fixture_wrong_grid'] = client.post('/predict/surface', json={'resolution': 31}).json()
    state = {'url': 'http://127.0.0.1:8000', 'offline': False, 'broken_grid': False}

    def transport(path, payload=None):
        if state['offline'] or (state['broken_grid'] and path == '/predict/surface'):
            raise requests.ConnectionError('private fixture details')
        return copy.deepcopy(responses[path])

    monkeypatch.setattr(comparative, 'api_url', lambda: state['url'])
    monkeypatch.setattr(comparative, 'request', transport)
    monkeypatch.setattr(legacy, 'get_api_url', lambda: state['url'])
    monkeypatch.setattr(legacy, 'get_api_state', lambda _: (transport('/health'), transport('/model-info')))

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return transport('/predict')

    monkeypatch.setattr(legacy.requests, 'post', lambda *args, **kwargs: Reply())

    def start(section):
        app = AppTest.from_string(UI_FIXTURE, default_timeout=20)
        app.session_state['fixture_section'] = section
        return app.run()

    return start, responses, state


BUTTONS = {'comparison': 'Compare trained models', 'legacy': 'Analyze with FastAPI',
           'activation': 'Trace trained network', 'surface': 'Generate response surface'}
DOWNLOADS = {'comparison': 'Download live comparison', 'legacy': 'Download prediction + interpretation (JSON)',
             'activation': 'Download activation trace', 'surface': 'Download grid (JSON)'}


def click_prediction(app, section):
    next(button for button in app.button if button.label == BUTTONS[section]).click().run()


def has_prediction(app, section):
    assert not app.exception
    return any(button.proto.label == DOWNLOADS[section] for button in app.get('download_button'))


@pytest.mark.parametrize('case,section', [
    ('C11', 'comparison'), ('C12', 'comparison'), ('C13', 'legacy'),
    ('C14', 'comparison'), ('C15', 'legacy'), ('C16', 'activation'),
    ('C17', 'surface'), ('C18', 'surface'), ('C19', 'surface'),
], ids=lambda value: value)
def test_malformed_success_is_not_rendered_or_downloaded(ui, case, section):
    start, replies, _ = ui
    app = start(section)
    click_prediction(app, section)
    assert has_prediction(app, section)

    if case == 'C11':
        replies['/predict/compare']['isolation_forest'].update(event_id='wrong', reference_region='wrong')
    elif case == 'C12':
        replies['/predict/compare']['autoencoder'].pop('standardized_squared_errors')
    elif case == 'C13':
        replies['/predict'].pop('classification')
    elif case == 'C14':
        replies['/predict/compare']['autoencoder']['anomaly_score'] = float('nan')
    elif case == 'C15':
        replies['/predict']['anomaly_score'] = float('nan')
    elif case == 'C16':
        replies['/predict/activations']['layers'] = [[]]
    elif case == 'C17':
        replies['/predict/surface']['isolation_forest']['percentiles'] = [50.]
    elif case == 'C18':
        replies['/predict/surface'] = replies['fixture_wrong_grid']
    else:
        replies['/predict/surface']['isolation_forest']['percentiles'][0] = float('nan')

    click_prediction(app, section)
    assert not has_prediction(app, section)
    assert app.error


@pytest.mark.parametrize('section,path,score_key,errors_key,state_key', [
    ('comparison', '/predict/compare', 'anomaly_score', 'standardized_squared_errors', 'cmp_result'),
    ('activation', '/predict/activations', 'score', 'errors', 'act_result'),
], ids=['comparison', 'activation'])
@pytest.mark.parametrize('score,errors', [
    (1., [-1., 3.]),
    (-1., [0., 0.]),
    (1., [2., 2.]),
], ids=['negative-feature-error', 'negative-mse', 'inconsistent-mse'])
def test_invalid_reconstruction_mse_is_not_rendered_or_downloaded(
    ui, section, path, score_key, errors_key, state_key, score, errors,
):
    start, replies, _ = ui
    app = start(section)
    click_prediction(app, section)
    assert has_prediction(app, section)

    output = replies[path]
    if section == 'comparison':
        output = output['autoencoder']
        output['classification'] = 'within_reference_range'
    output.update({score_key: score, errors_key: errors})

    click_prediction(app, section)
    assert not has_prediction(app, section)
    assert not app.metric
    assert state_key not in app.session_state
    assert app.error


def validate_autoencoder_outputs(api, payload, errors=None):
    from shared.inference_contracts import ComparativeModels, validate_activation, validate_comparison

    with TestClient(api) as client:
        models = ComparativeModels.model_validate(client.get('/models').json())
        comparison = client.post('/predict/compare', json=payload).json()
        activation = client.post('/predict/activations', json=payload).json()
    if errors is not None:
        score = float(errors.mean())
        comparison['autoencoder'].update(anomaly_score=score, standardized_squared_errors=errors.tolist(),
                                        classification='within_reference_range')
        activation.update(score=score, errors=errors.tolist())
        # A legitimate negative Isolation Forest score remains valid.
        comparison['isolation_forest'].update(anomaly_score=-1., classification='within_reference_range')
    assert validate_comparison(comparison, payload, models) == comparison
    assert validate_activation(activation, payload, models) == activation


@pytest.mark.parametrize('errors', [
    np.array([1., np.nextafter(np.float32(1.), np.float32(2.))], dtype=np.float32),
    np.zeros(2, dtype=np.float32),
], ids=['float32-rounding', 'zero-error'])
def test_valid_reconstruction_mse(api, errors):
    if errors.any():
        assert float(errors.mean()) != sum(errors.tolist()) / 2
    validate_autoencoder_outputs(api, EVENT, errors)


@pytest.mark.parametrize('magnitude', [-2., 10.])
@pytest.mark.parametrize('depth', [-20., 750.])
def test_reconstruction_mse_at_supported_boundaries(api, magnitude, depth):
    validate_autoencoder_outputs(api, dict(EVENT, magnitude=magnitude, depth_km=depth))


def test_surface_rejects_negative_autoencoder_mse_but_accepts_negative_forest_score(api):
    from pydantic import ValidationError
    from shared.inference_contracts import SurfaceResponse

    with TestClient(api) as client:
        surface = client.post('/predict/surface', json={'resolution': 5}).json()
    surface['isolation_forest']['scores'][0] = -1.
    surface['isolation_forest']['flagged'][0] = False
    assert SurfaceResponse.model_validate(surface).isolation_forest.scores[0] == -1.

    surface['autoencoder']['scores'][0] = -1.
    surface['autoencoder']['flagged'][0] = False
    with pytest.raises(ValidationError, match='greater than or equal to 0'):
        SurfaceResponse.model_validate(surface)


@pytest.mark.parametrize('case', ['S38', 'S39', 'R01', 'R02', 'I05'])
def test_stale_results_are_removed(ui, case):
    start, replies, state = ui
    section = 'legacy' if case == 'I05' else 'surface'
    app = start(section)
    click_prediction(app, section)
    assert has_prediction(app, section)
    if case == 'I05':
        replies['/model-info']['threshold'] += 0.01
    elif case == 'S38':
        replies['/models']['autoencoder']['model_fingerprint'] = 'f' * 64
    elif case == 'S39':
        state['offline'] = True
    elif case == 'R01':
        state['url'] = 'http://127.0.0.1:8001'
    else:
        app.slider(key='cmp_res').set_value(31)
    app.run()
    assert not has_prediction(app, section)
    if case == 'R01':
        state['url'] = 'http://127.0.0.1:8000'
    if case == 'R02':
        app.slider(key='cmp_res').set_value(30)
    if case in {'R01', 'R02'}:
        # Revert the setting while the API is still healthy, before testing an outage.
        app.run()
        assert not has_prediction(app, section)
        state['offline'] = True
        app.run()
        assert not has_prediction(app, section)
        state['offline'] = False
        app.run()
        assert not has_prediction(app, section)


def test_historical_errors_do_not_expose_sensitive_details(ui, monkeypatch, tmp_path):
    from src import ml_comparative_dashboard as comparative, ml_intelligence as legacy

    secret_path = tmp_path / 'private-catalog.csv'
    monkeypatch.setattr(comparative, 'SOURCE', secret_path)
    comp = AppTest.from_string('from src.ml_comparative_dashboard import render_section; render_section()').run()
    assert any('Historical comparison blocked' in error.value for error in comp.error)
    assert str(secret_path) not in str(comp)

    def fail(*args):
        raise OSError(str(secret_path))

    monkeypatch.setattr(legacy, 'load_checked_diagnostics', fail)
    start, _, _ = ui
    app = start('legacy')
    app.button(key='v02_load_charts').click().run()
    assert any('Historical charts blocked' in error.value for error in app.error)
    assert str(secret_path) not in str(app)
