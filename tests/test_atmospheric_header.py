from datetime import datetime, timezone

import pytest

from src import atmospheric_header as header


@pytest.fixture
def weather(monkeypatch):
    now = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(header, 'datetime', FixedClock)
    return {
        'weather_code': 45, 'is_day': 1, 'wind_speed_10m': 32,
        'wind_gusts_10m': 36, 'temperature_2m': 12,
        'relative_humidity_2m': 82, 'pressure_msl': 1017,
        'time': '2026-01-15T11:45', 'retrieved': '2026-01-15 12:00:00',
    }


@pytest.mark.parametrize(('code', 'day', 'expected'), [
    (45, 1, 'fog'), (48, 0, 'fog'), (3, 1, 'cloud'),
    (0, 0, 'night'), (0, 1, 'sun'), (63, 1, 'rain'),
    (73, 0, 'snow'), (95, 1, 'storm'),
])
def test_elevated_wind_preserves_primary_scene(weather, code, day, expected):
    assert header.scene(dict(weather, weather_code=code, is_day=day)) == expected


def test_fog_keeps_secondary_wind_effect(weather, monkeypatch):
    rendered = []
    monkeypatch.setattr(header, 'current_weather', lambda *_: weather)
    monkeypatch.setattr(header.st, 'markdown', lambda content, **_: rendered.append(content))

    header.render_header(True)
    markup = rendered[0].split('</style>', 1)[1]
    assert 'class="hs-scene fog"' in markup
    assert 'class="hs-particle2 hs-flow2"' in markup
    assert '32.0 km/h' in markup


@pytest.mark.parametrize(('enabled', 'mode'), [
    (True, 'Static Background'), (False, 'Live Model Weather'),
])
def test_static_state_preserves_weather_provenance(weather, monkeypatch, enabled, mode):
    rendered = []
    monkeypatch.setattr(header, 'current_weather', lambda *_: dict(weather, weather_code=95))
    monkeypatch.setattr(header.st, 'markdown', lambda content, **_: rendered.append(content))

    header.render_header(enabled, mode)
    markup = rendered[0].split('</style>', 1)[1]
    assert 'class="hs-v2 still"' in markup
    assert 'Static background.' in markup
    assert 'Illustrative weather motion.' not in markup
    assert 'class="hs-particle2' not in markup
    assert 'Open-Meteo · model-derived reference-point conditions' in markup
    assert '1017.0 hPa' in markup
    assert 'Valid 2026-01-15T11:45 UTC' in markup
    assert 'Retrieved 2026-01-15 12:00:00 UTC' in markup
