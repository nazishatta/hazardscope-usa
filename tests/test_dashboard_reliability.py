"""Deterministic reproductions of the approved dashboard reliability findings."""

import base64
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import atmospheric_header, disaster_history_intelligence, providers
from src.weather_timeline_animation import weather_timeline_html


APP = Path(__file__).resolve().parents[1] / 'app.py'
FAILURE_MESSAGE = 'The NWS alert request failed. Active alerts are unavailable for this region. Try fetching again.'
FORECAST_FIELDS = (
    'temperature_2m', 'pressure_msl', 'wind_speed_10m', 'wind_gusts_10m', 'precipitation',
)


def metric(app, label):
    return next(item.value for item in app.metric if item.label == label)


def errors(app):
    assert not app.exception
    return [error.value for error in app.error]


def assert_tsunami_links(app):
    links = {item.proto.label: item.proto.url for item in app.get('link_button')}
    assert links['NOAA historical tsunami database'].startswith('https://www.ncei.noaa.gov/')
    assert links['Official tsunami warning center'] == 'https://www.tsunami.gov/'


def forecast_response(times, values):
    return {
        'timezone': 'GMT',
        'utc_offset_seconds': 0,
        'current': {'wind_speed_10m': 12.5, 'pressure_msl': 1013, 'temperature_2m': 8},
        'current_units': {'wind_speed_10m': 'km/h'},
        'hourly': {'time': times, **{field: values for field in FORECAST_FIELDS}},
    }


def animation_payload(html):
    return json.loads(re.search(r'const cfg=(\{.*?\}),pts=', html).group(1))


@pytest.fixture
def dashboard(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(atmospheric_header, 'current_weather', lambda *_: None)
    monkeypatch.setitem(disaster_history_intelligence.LOADERS, 'hurricanes', lambda: ([], {}))

    nws = {'features': []}
    nws_calls = []
    forecast = forecast_response(['2026-03-08T07:00', '2026-03-08T06:00'], [20.0, 5.0])

    def fetch(url, params=None, **kwargs):
        if url == providers.NWS_URL:
            nws_calls.append(dict(params))
            if isinstance(nws['features'], Exception):
                raise nws['features']
            return nws
        if url == providers.METEO_URL:
            assert params['timezone'] == 'UTC'
            return forecast
        pytest.fail(f'Unexpected source request: {url}')

    monkeypatch.setattr(providers, 'fetch_json', fetch)
    yield AppTest.from_file(str(APP)).run(timeout=20), nws, nws_calls
    st.cache_data.clear()


def fetch_alerts(app, entry):
    if entry == 'workspace':
        app.button(key='haz_nws_fetch_main').click().run()
    else:
        next(button for button in app.sidebar.button if 'Fetch active NWS warnings' in button.label).click().run()


@pytest.mark.parametrize('entry', ['workspace', 'sidebar'])
def test_nws_failure_persists_without_leaking_details_and_recovers(dashboard, entry):
    app, nws, calls = dashboard
    assert_tsunami_links(app)
    assert errors(app) == []
    assert metric(app, 'NWS alerts at fetch') == '—'

    nws['features'] = providers.DataSourceError('https://source.invalid/?key=secret-test-token')
    fetch_alerts(app, entry)
    assert errors(app) == [FAILURE_MESSAGE]
    assert 'secret-test-token' not in str(app)
    assert metric(app, 'NWS alerts at fetch') == '—'
    assert not any('returned no active alerts' in item.value for item in app.info)
    assert_tsunami_links(app)

    app.run()
    assert errors(app) == [FAILURE_MESSAGE]
    assert len(calls) == 1

    nws['features'] = []
    fetch_alerts(app, entry)
    assert errors(app) == []
    assert metric(app, 'NWS alerts at fetch') == '0'
    assert any('returned no active alerts' in item.value for item in app.info)
    assert len(calls) == 2
    assert_tsunami_links(app)
    # A subsequent request with the same key can still use the existing source cache.
    fetch_alerts(app, 'sidebar')
    assert len(calls) == 2

    st.cache_data.clear()
    nws['features'] = providers.DataSourceError('Source unavailable on refresh')
    fetch_alerts(app, 'sidebar')
    assert errors(app) == [FAILURE_MESSAGE]
    assert metric(app, 'NWS alerts at fetch') == '—'

    region = next(item for item in app.sidebar.selectbox if item.label == 'State / region')
    region.set_value('AK').run()
    assert errors(app) == []
    assert metric(app, 'NWS alerts at fetch') == '—'
    assert_tsunami_links(app)


def test_tsunami_links_survive_empty_alert_filters(dashboard):
    app, nws, _ = dashboard
    nws['features'] = [{
        'id': 'fixture-alert',
        'properties': {'event': 'Flood Warning', 'severity': 'Moderate', 'urgency': 'Expected'},
    }]
    fetch_alerts(app, 'workspace')
    assert errors(app) == []
    assert metric(app, 'Matching NWS alerts') == '1'
    assert_tsunami_links(app)

    app.selectbox(key='haz_nws_severity').set_value('Severe').run()
    assert not app.exception
    assert metric(app, 'Matching NWS alerts') == '0'
    assert metric(app, 'NWS alerts at fetch') == '1'
    assert any('No alerts match these filters' in item.value for item in app.info)
    assert_tsunami_links(app)


def test_interpretation_guide_label_and_content_change_together(dashboard):
    app, _, _ = dashboard
    key = 'haz_cross_interpretation_button'
    for index, (visible, label) in enumerate([
        (False, '📖 Show Interpretation Guide'),
        (True, '📖 Hide Interpretation Guide'),
        (False, '📖 Show Interpretation Guide'),
    ]):
        assert not app.exception
        assert app.button(key=key).label == label
        assert any('How to compare these sources responsibly' in item.value for item in app.markdown) == visible
        if index < 2:
            app.button(key=key).click().run()


@pytest.mark.parametrize('city,coordinates,zone,utc_times,local_times', [
    ('Chicago', (41.88, -87.63), 'America/Chicago',
     ['2026-03-08T07:00', '2026-03-08T08:00', '2026-03-08T09:00'],
     ['01:00 CST', '03:00 CDT', '04:00 CDT']),
    ('New York', (40.71, -74.01), 'America/New_York',
     ['2026-11-01T05:00', '2026-11-01T06:00', '2026-11-01T07:00'],
     ['01:00 EDT', '01:00 EST', '02:00 EST']),
])
def test_point_forecast_utc_across_daylight_saving(monkeypatch, city, coordinates, zone, utc_times, local_times):
    def fetch(url, params, **kwargs):
        assert url == providers.METEO_URL
        assert (params['latitude'], params['longitude']) == coordinates
        assert params['timezone'] == 'UTC'
        return forecast_response(list(reversed(utc_times)), [10.0, 30.0, 15.0])

    monkeypatch.setattr(providers, 'fetch_json', fetch)
    current, hourly, meta = providers.weather_point(*coordinates)
    expected = pd.to_datetime(utc_times, utc=True)
    assert hourly['time'].tolist() == expected.tolist()
    assert hourly['time'].dt.tz_convert(zone).dt.strftime('%H:%M %Z').tolist() == local_times
    assert hourly['wind_speed_10m'].tolist() == [15.0, 30.0, 10.0]
    assert hourly['time'].diff().dropna().dt.total_seconds().tolist() == [3600, 3600]
    assert current['wind_speed_10m'] == 12.5
    assert meta['timezone'] == 'GMT'
    assert meta['utc_offset_seconds'] == 0
    assert meta['query']['timezone'] == 'UTC'
    assert meta['returned'] == 3

    cfg = animation_payload(weather_timeline_html(hourly, 'wind_speed_10m', city))
    assert [pd.Timestamp(ms, unit='ms', tz='UTC') for ms, _ in cfg['points']] == expected.tolist()
    assert [value for _, value in cfg['points']] == [15.0, 30.0, 10.0]
    assert f'peak occurs at {expected[1]:%b %d, %H:%M} UTC' in cfg['insight']


def test_forecast_rejects_non_utc_response(monkeypatch):
    response = forecast_response(['2026-12-10T00:00'], [15.0])
    response.update(timezone='America/Chicago', utc_offset_seconds=-21600)
    monkeypatch.setattr(providers, 'fetch_json', lambda *args, **kwargs: response)
    with pytest.raises(providers.DataSourceError, match='zero UTC offset'):
        providers.weather_point(41.88, -87.63)


def test_animation_does_not_relabel_naive_time():
    hourly = pd.DataFrame({'time': pd.to_datetime(['2026-12-10 00:00']), 'wind_speed_10m': [15.0]})
    assert 'timestamps are missing a time zone' in weather_timeline_html(hourly, 'wind_speed_10m')


def test_forecast_chart_animation_and_explanation_share_utc_data(dashboard):
    app, _, _ = dashboard
    app.button(key='haz_cross_fetch_weather').click().run()
    assert errors(app) == []
    chart, = (json.loads(item.proto.spec) for item in app.get('plotly_chart'))
    iframe = next(item.proto.srcdoc for item in app.get('iframe') if 'const cfg=' in item.proto.srcdoc)
    cfg = animation_payload(iframe)
    assert chart['layout']['xaxis']['title']['text'] == 'Forecast time (UTC)'
    assert chart['layout']['yaxis']['title']['text'] == '10 m wind speed (km/h)'
    trace = chart['data'][0]
    assert pd.to_datetime(trace['x'], utc=True).tolist() == [
        pd.Timestamp(ms, unit='ms', tz='UTC') for ms, _ in cfg['points']
    ]
    trace_y = trace['y']
    if isinstance(trace_y, dict):
        trace_y = np.frombuffer(base64.b64decode(trace_y['bdata']), dtype=trace_y['dtype']).tolist()
    assert trace_y == [value for _, value in cfg['points']] == [5.0, 20.0]
    assert 'Mar 08, 07:00 UTC' in cfg['insight']
    assert any(r'Selected hourly forecast metric: 10 m wind speed \(km/h\)' in item.value for item in app.markdown)
    assert metric(app, '10 m wind') == '12.5 km/h'
    assert app.session_state['meta_weather']['utc_offset_seconds'] == 0
