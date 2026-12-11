"""Regression checks for scientific scope, coverage and source validation."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient
from shapely.geometry import box

from src import seismic_geography as geo


@pytest.fixture(scope='module')
def model_routes():
    from backend import comparative

    app = FastAPI()
    for route in (comparative.compare, comparative.surface, comparative.activations):
        app.post(f'/predict/{route.__name__}')(route)
    return TestClient(app), comparative, comparative.load_models()


@pytest.mark.parametrize('magnitude,depth,expected', [
    (2.99, 0, ['Magnitude below catalog selection minimum of 3.0.']),
    (3, -1, ['Negative depth is clipped to zero before model feature transformation.']),
    (2.99, -1, ['Magnitude below catalog selection minimum of 3.0.',
                'Negative depth is clipped to zero before model feature transformation.']),
    (3, 0, []),
])
def test_scope_warnings_and_numerical_consistency(model_routes, monkeypatch, magnitude, depth, expected):
    client, comparative, models = model_routes
    monkeypatch.setattr(comparative, 'ready', lambda: models)

    def post(name, payload):
        response = client.post(f'/predict/{name}', json=payload)
        assert response.status_code == 200
        return response.json()

    event = {'magnitude': magnitude, 'depth_km': depth, 'reference_region': 'california_bbox'}
    comparison = post('compare', event)
    activation = post('activations', event)
    grid = post('surface', {'magnitude_min': magnitude, 'depth_min': depth, 'resolution': 5})
    assert comparison['scope_warnings'] == activation['scope_warnings'] == grid['scope_warnings'] == expected
    assert activation['input']['depth_km'] == grid['depth_km'][0] == depth
    clipped = post('compare', dict(event, depth_km=max(0, depth)))
    for model in ('isolation_forest', 'autoencoder'):
        score = comparison[model]['anomaly_score']
        assert score == clipped[model]['anomaly_score']
        assert grid[model]['scores'][0] == pytest.approx(score, abs=1e-6)
    assert activation['score'] == comparison['autoencoder']['anomaly_score']


@pytest.fixture
def geography():
    regions = [
        {'fips': fips, 'name': name, 'abbr': abbr, 'geometry': box(-124, 36, -121, 39)}
        for fips, name, abbr in [('06', 'California', 'CA'), ('32', 'Nevada', 'NV'), ('02', 'Alaska', 'AK')]
    ]
    population = pd.DataFrame({'fips': ['06', '02'], 'population': [1000000, 500000]})
    points = pd.DataFrame({'fips': ['32'], 'lat': [38.0], 'lon': [-118.0], 'magnitude': [4.0]})
    return points, regions, population


def test_coverage_zeroes_and_unavailable_hover(geography):
    points, regions, population = geography
    stats = geo.build_statistics(points, regions, population)
    states = stats.set_index('abbr')
    assert states.loc['CA', 'events'] == states.loc['CA', 'rate_million'] == 0
    assert states.loc['NV', 'events'] == 1
    assert pd.isna(states.loc['NV', 'rate_million'])
    assert pd.isna(states.loc['AK', 'events'])
    assert pd.isna(states.loc['AK', 'rate_million'])
    exported = pd.read_csv(io.StringIO(stats.to_csv(index=False))).set_index('abbr')
    assert exported.loc['CA', 'events'] == 0 and pd.isna(exported.loc['AK', 'events'])
    figure, classes = geo.map_figure(stats, points, regions)
    hover_rows = {tuple(row) for trace in figure.data if trace.type == 'choropleth' for row in trace.customdata}
    assert ('California', '0', '0.000', '1,000,000', 'Included') in hover_rows
    assert ('Nevada', '1', 'Unavailable', 'Unavailable', 'Census population unavailable') in hover_rows
    assert ('Alaska', 'Unavailable', 'Unavailable', '500,000', 'Outside selected USGS query area') in hover_rows
    assert len(classes) == 1


def test_quantile_boundaries_and_nonfinite_values(geography, monkeypatch):
    assert geo.classify_quantiles([np.nan, np.inf, -np.inf]) == ([], [])
    assert geo.classify_quantiles([2, 2, np.inf])[0] == [2]
    assert geo.classify_quantiles([0, 0, 0, 0, 1])[0][0] == 0
    assert len(geo.classify_quantiles([0, 0, 0, 0, 1])[0]) < 6
    close = [1.0, np.nextafter(1., 2.), np.nextafter(np.nextafter(1., 2.), 2.)]
    breaks, labels = geo.classify_quantiles(close, max_classes=2)
    assert breaks == close
    assert labels == [f'[{breaks[0]}, {breaks[1]}]', f'({breaks[1]}, {breaks[2]}]']

    points, regions, population = geography
    stats = geo.build_statistics(points, regions, population)
    stats['in_query_footprint'] = True
    stats['rate_million'] = [0., 5., 10.]
    classify = geo.classify_quantiles
    monkeypatch.setattr(geo, 'classify_quantiles', lambda values: classify(values, max_classes=2))
    figure, labels = geo.map_figure(stats, points, regions)
    assert list(figure.data[0].z) == [0, 0, 1]
    assert labels == ['[0.0, 5.0]', '(5.0, 10.0]']


def test_epicenter_cap_preserves_aggregates(geography):
    point, regions, population = geography
    count = geo.EPICENTER_LIMIT + 5
    points = pd.concat([point] * count, ignore_index=True).assign(
        magnitude=np.linspace(3, 8, count), place=[str(i) for i in range(count)])
    stats = geo.build_statistics(points, regions, population)
    figure, _ = geo.map_figure(stats, points, regions, measure='events')
    assert stats['events'].sum() == count
    assert figure.layout.meta == {'epicenters_displayed': geo.EPICENTER_LIMIT, 'epicenters_available': count}
    assert set(figure.data[-1].text) == {str(i) for i in range(5, count)}


@pytest.fixture
def acs_rows():
    codes = [f'{code:02}' for code in range(1, 57) if code not in {3, 7, 14, 43, 52}]
    return [['NAME', 'B01003_001E', 'state'], *[
        [f'Fixture {code}', '100', code] for code in [*codes, '72']
    ]]


@pytest.mark.parametrize('status,body', [
    (200, b'<html>simulated-secret</html>'),
    (200, b'[["NAME","B01003_001E","state"],["California","simulated-secret","06"]]'),
    (403, b'simulated-secret'),
    (200, 'truncated'),
    (200, 'unexpected_fips'),
])
def test_bad_census_response_keeps_valid_caches(tmp_path, monkeypatch, acs_rows, status, body):
    # Stand in for the separately parsed shapefile to isolate ACS download behavior.
    boundaries = b'validated boundary fixture'
    monkeypatch.setattr(geo, '_valid_boundaries', lambda raw: raw == boundaries)
    population = json.dumps(acs_rows).encode()
    if body == 'truncated':
        body = json.dumps(acs_rows[:2]).encode()
    elif body == 'unexpected_fips':
        body = json.dumps([*acs_rows[:-1], ['Guam', '100', '66']]).encode()

    def get(url, **kwargs):
        response = requests.Response()
        response.url = url
        response.status_code = status if url.startswith(geo.POPULATION_URL) else 200
        response._content = body if url.startswith(geo.POPULATION_URL) else boundaries
        return response

    def initial_get(url, **kwargs):
        response = get(url, **kwargs)
        response.status_code = 200
        if url.startswith(geo.POPULATION_URL):
            response._content = population
        return response

    key = 'simulated-api-key'
    zip_path, pop_path = geo.obtain_sources(tmp_path, get=initial_get, api_key=key)
    with pytest.raises(geo.CensusSourceError) as error:
        geo.obtain_sources(tmp_path, refresh=True, get=get, api_key=key)
    message = str(error.value)
    assert '2024 ACS state population' in message and f'HTTP {status}' in message
    assert 'simulated-' not in message and 'https://' not in message
    assert zip_path.read_bytes() == boundaries and pop_path.read_bytes() == population
    assert geo.obtain_sources(tmp_path, get=lambda *_a, **_k: pytest.fail('Unexpected download')) == (zip_path, pop_path)


def test_complete_acs_coverage_accepts_unavailable_individual_estimates(tmp_path, acs_rows):
    acs_rows[1][1] = None
    acs_rows[2][1] = '-666666666'
    raw = json.dumps(acs_rows).encode()
    assert geo._valid_acs(raw)
    path = tmp_path / 'population.json'
    path.write_bytes(raw)
    population = geo.load_population(path).set_index('fips')['population']
    assert len(population) == 52
    assert population[population.isna()].index.tolist() == ['01', '02']
    assert population.loc[['06', '11', '72']].tolist() == [100, 100, 100]


def test_zip_without_shapefile_is_invalid():
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        archive.writestr('unexpected.txt', 'simulated-secret')
    assert not geo._valid_boundaries(raw.getvalue())
