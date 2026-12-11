"""HazardScope USA — live API-driven U.S. natural hazards visualization dashboard."""
from src import adaptive_nlg as nlg
from src.wind_canvas import wind_canvas_html
from src.wind_surface import smoothed_wind_map
import streamlit.components.v1 as components
from datetime import datetime, timezone
import time
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.geo import STATES, STATE_CODES, state_name, center_for, bounds_for
from src.providers import (DataSourceError, usgs_earthquakes, nws_alerts, fema_declarations,
                           weather_point, wind_grid)
from src.visuals import (earthquake_map,density_fig,timeline_fig,depth_fig,wind_flow_figure,wind_speed_map,wind_field_surface,BG)
from src.seismic_animation import seismic_animation_html
from src.seismic_geography import render_section as render_seismic_geography
import streamlit.components.v1 as seismic_components
from src.alert_intelligence import render_alerts as render_nws_intelligence, render_tsunami_resources

st.set_page_config(page_title='HazardScope USA · Natural Hazard Intelligence',page_icon='🌪️',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp{background:radial-gradient(ellipse at 90% 0%,#142c3b 0%,transparent 42%),#080c15;color:#eaf0fa}
[data-testid="stSidebar"]{background:linear-gradient(165deg,#142335,#101828 65%);border-right:1px solid #2a3c50}
[data-testid="stMetric"]{background:linear-gradient(145deg,#192b40,#111d2e);border:1px solid #344960;border-radius:14px;padding:16px 18px;height:100%}
[data-testid="stMetricLabel"]{color:#c5d5e8}
.stMainBlockContainer{padding-top:4.5rem}
.st-key-headline_metrics{container-type:inline-size}
.st-key-headline_metrics [data-testid="stMetric"]{padding:8px 10px}
.st-key-headline_metrics [data-testid="stMetricLabel"]{min-height:0}
.st-key-headline_metrics [data-testid="stMetricLabel"] p{white-space:normal;overflow-wrap:anywhere}
.st-key-headline_metrics [data-testid="stMetricValue"]{font-size:clamp(1rem,5cqi,1.75rem)}
@container (max-width: 560px){
  .st-key-headline_metrics [data-testid="stHorizontalBlock"]{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5rem}
  .st-key-headline_metrics [data-testid="stColumn"]{width:100%;min-width:0}
}
.stButton>button[kind="primary"]{background:#34e3c0;color:#06141b;border-radius:9px;font-weight:700;border:1px solid #34e3c0}
button:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid #e9bc72!important;outline-offset:3px}
h1,h2,h3{letter-spacing:-.025em;line-height:1.2}
div[data-testid="stAlert"]{border-radius:10px}
[data-testid="stCaptionContainer"]{color:#b4c4d7}
[data-testid="stTabs"] [role="tablist"]{gap:.25rem;border-bottom:1px solid #354960}
[data-testid="stTabs"] [role="tab"]{padding:.65rem .7rem;min-height:44px}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]{color:#34e3c0;background:#142c39;border-radius:8px 8px 0 0}
.hs-hero{border:1px solid #34546b;border-radius:18px;padding:clamp(20px,4vw,42px);background:radial-gradient(ellipse at 92% 15%,#1b4c55,transparent 48%),repeating-linear-gradient(115deg,transparent 0,transparent 40px,#75b7c20b 41px,transparent 42px),linear-gradient(125deg,#152b40,#0c1726);margin-bottom:18px}
.hs-hero h1{font-size:clamp(2rem,4vw,3.4rem);margin:.35em 0;color:#f0f6ff}
.hs-hero p{max-width:800px;color:#c9d9e9;line-height:1.65;margin:.6em 0}
.hs-kicker{font-size:.75rem;letter-spacing:.15em;color:#34e3c0;font-weight:700}
.hs-workspace{border-left:3px solid #34e3c0;padding:12px 16px;margin:18px 0;background:linear-gradient(90deg,#172a3b,transparent);border-radius:0 8px 8px 0}
.hs-workspace strong{display:block;color:#eaf2ff;font-size:1.08rem;margin:4px 0}
.hs-workspace p{margin:0;color:#b9cce0;font-size:.9rem}
@media(prefers-reduced-motion:reduce){.hs-hero,.hs-workspace{animation:none!important;transition:none!important}}
</style>''',unsafe_allow_html=True)

def workspace_header(index, title, description):
    # Only fixed, developer-authored strings are passed to this helper.
    st.markdown(f'<div class="hs-workspace"><div class="hs-kicker">WORKSPACE {index} / HAZARDSCOPE</div><strong>{title}</strong><p>{description}</p></div>', unsafe_allow_html=True)


@st.cache_data(ttl=180,show_spinner=False)
def cache_quakes(days,mag,depth,bounds):return usgs_earthquakes(days,mag,depth,bounds=bounds)
@st.cache_data(ttl=180,show_spinner=False)
def cache_alerts(state):return nws_alerts(state)
@st.cache_data(ttl=900,show_spinner=False)
def cache_fema(state,year):return fema_declarations(state,year)
@st.cache_data(ttl=300,show_spinner=False)
def cache_utc_weather(lat,lon,days):return weather_point(lat,lon,days)
@st.cache_data(ttl=900,show_spinner=False)
def cache_wind(bounds,rows,cols):return wind_grid(bounds,rows,cols)

for k in ('quakes','alerts','fema','weather','wind'):
    st.session_state.setdefault('data_'+k,None)
    st.session_state.setdefault('meta_'+k,None)
    st.session_state.setdefault('key_'+k,None)

st.sidebar.markdown('## ◈ HazardScope USA')
st.sidebar.caption('LIVE SOURCES · INTERACTIVE RESEARCH')
region_choice=st.sidebar.selectbox('State / region',['US']+STATE_CODES,
    format_func=lambda c: '🇺🇸 United States · broad region' if c=='US' else f'{state_name(c)} ({c})')
# HAZARDSCOPE_DBSCAN_ANIMATED_V2 · button immediately under State / region
# HAZARDSCOPE_DBSCAN_SIDEBAR_SHORTCUT_V1
# Shortcut is a deliberate USGS Fetch action if no matching records are loaded.
st.sidebar.markdown('**Spatial analysis · Quick access**')
dbscan_shortcut_clicked = st.sidebar.button(
    '🧭 Open DBSCAN', key='haz_dbscan_jump', width='stretch',
    help='Open Tab 03 with the actual DBSCAN cluster map first; fetch USGS data for these controls if needed.'
)
if dbscan_shortcut_clicked:
    st.session_state['haz_dbscan_focus'] = True
    st.session_state['haz_main_tab'] = '03 · Earthquakes'

center=center_for(region_choice)
st.sidebar.caption(f'Map center: {center[0]:.2f}°, {center[1]:.2f}° · USGS uses a geographic bounding box, not an exact state border.')
st.sidebar.divider()
st.sidebar.markdown('**Seismic query controls**')
days=st.sidebar.select_slider('Time window (days)',options=[1,3,7,14,30],value=7)
mag=st.sidebar.slider('Minimum magnitude',0.0,7.0,2.5,.5)
depth=st.sidebar.slider('Maximum depth (km)',25,700,700,25)
st.sidebar.markdown('**Visualization controls**')
header_mode = st.sidebar.selectbox('Weather background mode', ['Live Model Weather', 'Atmospheric Cycle', 'Static Background'], key='hs_weather_mode')
header_motion = st.sidebar.toggle('Atmospheric background motion', value=True, key='hs_atmospheric_motion', help='Turn off atmospheric motion without hiding current model weather information.')
marker_scale=st.sidebar.slider('Epicenter marker size',.5,2.0,1.0,.1)
heat_blur=st.sidebar.slider('Earthquake event-density smoothing',.8,5.0,2.2,.2)
show_map_density=st.sidebar.toggle('Overlay density glow on epicenters',value=True)
st.sidebar.divider()
st.sidebar.markdown('**Live refresh controls**')
auto_live = st.sidebar.toggle('Auto-refresh live data', value=False, help='Poll USGS, NWS, and point weather while this browser session remains connected. No background service is installed.')
refresh_minutes = st.sidebar.select_slider('Refresh interval (minutes)', options=[3, 5, 10, 15], value=5, disabled=not auto_live)
st.sidebar.caption('Manual Fetch remains available. Animated wind paths illustrate a sampled field; wind-grid sampling is manual to avoid excessive API requests.')
st.sidebar.markdown('**Data acquisition**')
fetch_quakes=st.sidebar.button('↻ Fetch USGS earthquakes',width='stretch',type='primary')
def request_nws_fetch():
    st.session_state['nws_fetch_requested'] = True


st.sidebar.button('↻ Fetch active NWS warnings',width='stretch',on_click=request_nws_fetch)
selected_center=center_for(region_choice)
forecast_days=st.sidebar.slider('Point forecast duration (days)',1,7,3)
fetch_weather=st.sidebar.button('↻ Fetch point weather',width='stretch')
fema_year=st.sidebar.slider('FEMA declarations since year',2015,2026,2023)
fetch_fema=st.sidebar.button('↻ Fetch FEMA history',width='stretch')
st.sidebar.caption('Data requests occur on Fetch, optional live polling, or when a workspace needs reference data. Results may be cached.')

bounds=bounds_for(region_choice)
quake_key=(days,mag,depth,tuple(bounds))
alert_key=region_choice
weather_query=(round(selected_center[0],3),round(selected_center[1],3),forecast_days)
weather_key=(*weather_query,'UTC')
fema_key=(region_choice,fema_year)


def do_fetch(source,key,callback):
    message = 'Fetching active NWS alerts…' if source == 'alerts' else f'Fetching and validating {source}…'
    with st.spinner(message):
        try:
            data,meta=callback()
        except (DataSourceError,ValueError,KeyError) as exc:
            if source == 'alerts':
                st.session_state['nws_failed_region'] = key
                if st.session_state.get('key_alerts') == key:
                    st.session_state['key_alerts'] = None
            else:
                st.error(f'{source}: {exc}. Earlier successful data, if any, remain available.')
            return
    if source == 'alerts':
        st.session_state.pop('nws_failed_region',None)
    st.session_state['data_'+source]=data
    st.session_state['meta_'+source]=meta
    st.session_state['key_'+source]=key
    st.toast(f'{source.upper()} request complete',icon='✅')

if fetch_quakes:do_fetch('quakes',quake_key,lambda:cache_quakes(days,mag,depth,tuple(bounds)))
if st.session_state.get('nws_failed_region') != alert_key:
    st.session_state.pop('nws_failed_region',None)
if st.session_state.pop('nws_fetch_requested',False):
    do_fetch('alerts',alert_key,lambda:cache_alerts(region_choice))
if fetch_fema:do_fetch('fema',fema_key,lambda:cache_fema(region_choice,fema_year))
if fetch_weather:
    def weather_call():
        cur,hour,meta=cache_utc_weather(*weather_query)
        return (cur,hour),meta
    do_fetch('weather',weather_key,weather_call)

if dbscan_shortcut_clicked:
    # This click explicitly requests a current USGS dataset; do not reuse stale regions/filters.
    if st.session_state.get('data_quakes') is None or st.session_state.get('key_quakes') != quake_key:
        do_fetch('quakes', quake_key, lambda: cache_quakes(days,mag,depth,tuple(bounds)))

# Streamlit fragment heartbeats are active only while this session is open.
# A full-app rerun is needed so the charts and headline metrics see refreshed data.
@st.fragment(run_every='30s')
def live_refresh_heartbeat():
    if not auto_live:
        return
    now = time.monotonic()
    last = st.session_state.get('auto_refresh_monotonic')
    previous_keys = st.session_state.get('auto_refresh_keys')
    keys = (quake_key, alert_key, weather_key)
    needs_refresh = (
        last is None or previous_keys != keys
        or now - last >= refresh_minutes * 60
    )
    if needs_refresh:
        # Store timestamp before network calls to prevent a loop on rerun.
        st.session_state['auto_refresh_monotonic'] = now
        st.session_state['auto_refresh_keys'] = keys
        # Clear source caches when polling to obtain a genuine new response.
        cache_quakes.clear()
        cache_alerts.clear()
        cache_utc_weather.clear()
        do_fetch('quakes', quake_key, lambda: cache_quakes(days, mag, depth, tuple(bounds)))
        do_fetch('alerts', alert_key, lambda: cache_alerts(region_choice))
        def refreshed_weather():
            current, hourly, metadata = cache_utc_weather(*weather_query)
            return (current, hourly), metadata
        do_fetch('weather', weather_key, refreshed_weather)
        st.session_state['auto_refresh_utc'] = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
        st.rerun(scope='app')
    else:
        remaining = max(0, int(refresh_minutes * 60 - (now - last)))
        st.caption(f'Auto-refresh active · last cycle: {st.session_state.get("auto_refresh_utc", "pending")} · next check in ~{remaining}s')

with st.sidebar:
    live_refresh_heartbeat()

quakes=st.session_state['data_quakes']; alerts=st.session_state['data_alerts']; fema=st.session_state['data_fema']
# HAZARDSCOPE_QUAKES_STALE_GUARD_V1
# Keep cached USGS records for reproducibility, but never present them for changed filters.
# The requested region is encoded into quake_key by bounds_for(region_choice).
quake_fetch_is_stale = (
    st.session_state.get('data_quakes') is not None
    and st.session_state.get('key_quakes') != quake_key
)
if quake_fetch_is_stale:
    quakes = None  # Hide stale hero, counts, maps, timeline, depth chart and joins.

weather=st.session_state['data_weather']; wind=st.session_state['data_wind']

from src.atmospheric_header import render_live_header
render_live_header(header_motion, header_mode, float(center[0]), float(center[1]), "United States reference point (not national average)" if region_choice == "US" else state_name(region_choice) + " reference point")
st.caption('Research and education only. Live data update on request or optional refresh; wind motion illustrates a sampled model field. Follow official agency warnings in emergencies.')

# Preserve stored results, but never relabel stale values as current.
def current_data(source, key):
    return st.session_state.get('data_'+source) if st.session_state.get('key_'+source)==key else None

def query_status(source, key):
    if source == 'alerts' and st.session_state.get('nws_failed_region') == key:
        return 'Fetch failed'
    if st.session_state.get('data_'+source) is None:
        return 'Not fetched'
    return 'Fetched snapshot' if st.session_state.get('key_'+source)==key else 'Stale — hidden'

nws_failed = st.session_state.get('nws_failed_region') == alert_key
if nws_failed:
    st.error('The NWS alert request failed. Active alerts are unavailable for this region. Try fetching again.')
alerts_current=None if nws_failed else current_data('alerts',alert_key)
fema_current=current_data('fema',fema_key)
weather_current=current_data('weather',weather_key)

q_count=len(quakes) if quakes is not None else None
a_count=len(alerts_current) if alerts_current is not None else None
f_count=(fema_current['disaster_id'].nunique() if fema_current is not None else None)
w_speed=(weather_current[0].get('wind_speed_10m') if weather_current else None)
with st.container(key='headline_metrics'):
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Recorded earthquakes',f'{q_count:,}' if q_count is not None else '—')
    c2.metric('NWS alerts at fetch',f'{a_count:,}' if a_count is not None else '—')
    c3.metric('Distinct FEMA disasters',f'{f_count:,}' if f_count is not None else '—')
    c4.metric('Model wind at center',f'{w_speed} km/h' if w_speed is not None else '—')

for src,key in [('quakes',quake_key),('alerts',alert_key),('fema',fema_key),('weather',weather_key)]:
    if st.session_state['data_'+src] is not None and st.session_state['key_'+src]!=key:
        st.warning(f'{src.upper()}: controls have changed since the last fetch. The saved result belongs to the earlier query; fetch again to update it.',icon='⚠️')

t1, t2, t3, t4, t5, t_ml, t6 = st.tabs(
    ["01 · Disaster history", "02 · Wind streamlines", "03 · Earthquakes",
     "04 · Active alerts & tsunami", "05 · Cross-source research",
     "06 · Seismic ML Intelligence", "07 · Methods & sources"],
    key="haz_main_tab", on_change="rerun",
)

with t3:
    workspace_header('03', 'Seismic geography', 'Recorded USGS events, spatial joins and exploratory density patterns.')
    # When using the sidebar shortcut, put DBSCAN first rather than scrolling through charts.
    if st.session_state.get('haz_dbscan_focus'):
        st.markdown('### DBSCAN · Spatial Clustering — Assignment Bonus')
        if quakes is not None and not quakes.empty:
            from src.quake_bonus import render_dbscan
            render_dbscan(quakes, region_choice, bool((st.session_state.get('meta_quakes') or {}).get('truncated')))
        else:
            st.warning('No matching USGS earthquakes are loaded. Use the USGS fetch button below or the sidebar Fetch button, then return to this section.')
        if st.button('↩ Standard earthquake view', key='haz_dbscan_focus_off'):
            st.session_state['haz_dbscan_focus'] = False
            st.rerun()
        st.divider()
    st.subheader('Where are earthquakes concentrated?')
    nlg.quakes(quakes, region_choice, days, mag, depth, quake_fetch_is_stale, bool((st.session_state.get('meta_quakes') or {}).get('truncated')))
    if quake_fetch_is_stale:
        st.warning(
            f'**New region or filters selected:** {state_name(region_choice) if region_choice != "US" else "United States"}. '
            'The previously fetched earthquakes have been hidden to prevent incorrect counts. '
            'Click **🌎 Fetch USGS earthquakes** below (or the sidebar Fetch button) '
            'to load observations for these settings.', icon='⚠️'
        )

    st.write('Explore where recorded earthquakes occur and how concentrations change over time. Use the sidebar to choose your region, time window, magnitude and depth.')
    if quakes is None:
        st.markdown('#### Explore Recent Earthquake Activity')
        st.write('Load real USGS earthquake records for the selected region, time window, magnitude, and depth. Your filters on the left determine which events are shown.')
        if st.button('🌎 Fetch USGS earthquakes', type='primary', width='stretch', key='fetch_earthquakes_main'):
            do_fetch('quakes', quake_key, lambda: cache_quakes(days, mag, depth, tuple(bounds)))
            if st.session_state.get('data_quakes') is not None and st.session_state.get('key_quakes') == quake_key:
                st.rerun()
    else:
        if quakes.empty:st.info('The fetched USGS query returned zero valid earthquake records. Lower the minimum magnitude or widen the date range.')
        # HAZARDSCOPE_SEISMIC_HERO_V1 — Earthquake tab only. Wind code is byte-for-byte preserved.
        st.markdown('#### Earthquake Activity & Hotspots')
        st.markdown('Watch how **recorded earthquakes accumulate over time**. Brighter hotspots indicate a greater concentration of events in the selected data. Press **Play time** to watch the timeline, **Play magnitude** to filter out smaller events, or switch between **event-count** and **magnitude-weighted** density.')
        quake_metadata = st.session_state.get('meta_quakes') or {}
        quake_fetch_time = str(quake_metadata.get('fetched_utc') or 'Not recorded')
        quake_fetched_key = st.session_state.get('key_quakes')
        a,b,c = st.columns(3)
        a.metric('Fetched events', f'{len(quakes):,}')
        b.metric('Fetched min. magnitude', f'M {quake_fetched_key[1]:.1f}+' if quake_fetched_key else '—')
        c.metric('Fetched period', f'{quake_fetched_key[0]} days' if quake_fetched_key else '—')
        st.caption(f'**Source:** USGS Earthquake Catalog · Fetched: {quake_fetch_time} · Uses stored API results; animation makes no new requests.')
        seismic_components.html(seismic_animation_html(quakes, region_choice, bounds), height=900, scrolling=False)
        # HAZARDSCOPE_ASSIGNMENT_CAPTIONS_V1: animated seismic map
        st.caption('**Animated seismic-density map:** USGS earthquake epicenters in a longitude/latitude geographic display with U.S. outlines for context; event-count density accumulates reported observations through UTC time. Optional magnitude-weighting is illustrative, not physical energy. Smoothing is adjusted within the animation; its slider is a display parameter, not a geodetic search radius. No choropleth classes or DBSCAN eps/min_samples apply to this animation. Query uses the current region bounding rectangle and magnitude/depth/time limits; missing or out-of-bounds records are not shown. This is neither shaking intensity nor a seismic-risk prediction.')
        with st.expander('How to interpret this animation'):
            st.markdown('''**Play time:** Events accumulate in recorded chronological order. The date slider lets you scrub the same dataset.\n\n**Play magnitude:** Raising the threshold hides smaller recorded events; it does not represent earthquakes growing stronger.\n\n**Event-count density:** Each event contributes equally. **Magnitude-weighted density:** Higher-magnitude events receive more weight using an illustrative transform, not physical seismic energy.\n\n**Smoothing:** Blends nearby epicenters into broader hotspots. Brighter areas mean greater displayed concentration, **not** measured shaking, damage, future probability or risk.\n\nUSGS geographic selection uses a bounding box; records and reporting coverage vary, and the downloaded query may be limited.''')
        # HAZARDSCOPE_ASSIGNMENT_GEOGRAPHY_V2: joined seismic geography (Earthquakes only)
        render_seismic_geography(quakes, region_choice, st.session_state.get('key_quakes'), st.session_state.get('meta_quakes'))
        # HAZARDSCOPE_DBSCAN_COORDINATED_BONUS_V1 · Earthquakes tab only
        from src.quake_bonus import render_coordinated, render_dbscan
        render_coordinated(quakes)
        if not st.session_state.get('haz_dbscan_focus'):
            with st.expander('DBSCAN clustering · sensitivity analysis (bonus)', expanded=True):
                render_dbscan(quakes, region_choice, bool((st.session_state.get('meta_quakes') or {}).get('truncated')))
        with st.expander('Explore individual earthquake epicenters (magnitude and depth)', expanded=False):
            fig=earthquake_map(quakes,marker_scale,show_map_density,heat_blur)
            st.plotly_chart(fig,width='stretch')
            st.caption(f'**Projection:** Plotly Albers USA. **Layer 1:** proportional-size epicenter symbols (magnitude); **Layer 2 (optional):** smoothed event-count density glow, smoothing setting {heat_blur:.1f}. **Color:** epicenter depth in km, continuous scale; no discrete choropleth classes here. **Exclusions:** approximate USGS query rectangle can contain offshore and cross-border points. This is not measured shaking or hazard risk.')
        # HAZARDSCOPE_STATIC_DENSITY_REMOVED_V2 — animated Canvas density below replaces the static Plotly surface.
        # HAZARDSCOPE_SEISMIC_CANVAS_V1 — Earthquake tab only; wind animation untouched
        if st.session_state['meta_quakes'].get('truncated'):
            st.warning('The event query hit its configured 2,500-event cap; counts and density may be incomplete. Raise magnitude or shorten the time window.')
        with st.expander('Inspect earthquake records'):
            st.dataframe(quakes.sort_values('time',ascending=False),width='stretch',hide_index=True)
            st.download_button('Download USGS events CSV',quakes.to_csv(index=False).encode('utf-8'),'usgs_events.csv','text/csv')

with t2:
    workspace_header('02', 'Atmospheric intelligence', 'Sampled model winds, spatial fields and illustrative particle motion.')
    st.subheader('WindFlow · Atmospheric Streamlines')
    st.write('Inspired by wind-flow visualizations: multicolored traces move through a grid of **current model-derived 10-meter winds** fetched from Open-Meteo. Particle movement is an illustrative flow animation of a snapshot — not a satellite recording or a time-evolving prediction.')
    col_a,col_b,col_c=st.columns(3)
    with col_a:quality=st.selectbox('Wind grid resolution',['Balanced · 8 × 13','Detailed · 10 × 16'],index=0)
    with col_b:particle_count=st.slider('Number of flowing paths',50,230,145,15)
    with col_c:st.caption('Higher detail increases network requests and rendering time. National grid covers the contiguous United States only.')
    regional_bounds=bounds_for(region_choice)
    if region_choice=='US':regional_bounds=(25,49,-124,-67)
    rows,cols=(10,16) if quality.startswith('Detailed') else (8,13)
    wind_key=(region_choice,tuple(regional_bounds),rows,cols)
    if st.button('🌬 Fetch & animate model winds',type='primary'):
        do_fetch('wind',wind_key,lambda:cache_wind(tuple(regional_bounds),rows,cols))
        wind=st.session_state['data_wind']
    if wind is None:
        st.info('Press Fetch above to sample a live weather-model wind field. No pre-generated or fabricated streamlines are displayed.')
        nlg.wind(None,region_choice,rows,cols,particle_count)
    elif st.session_state['key_wind']!=wind_key:
        st.warning('The wind field belongs to previous state/grid settings. Fetch again for the current settings.')
        nlg.wind(None,region_choice,rows,cols,particle_count)
    else:
        # LIGHTWEIGHT_WIND_CANVAS_V1: continuous 2D canvas, no Plotly frame redraw
        components.html(wind_canvas_html(wind, particle_count), height=515, scrolling=False)
        # HAZARDSCOPE_ASSIGNMENT_CAPTIONS_V1: wind-streamline map
        st.caption(f'**Wind streamline map:** 10-meter wind vectors from sampled model-grid coordinates; paths follow model wind direction and relative speed (requested particle traces: {particle_count}; actual count shown on map). Geographic context uses the selected approximate sampling rectangle; trajectories and playback speed are illustrative, not observed air parcels or elapsed forecast time. No choropleth classes, heatmap radius or DBSCAN parameters apply. Missing grid samples and locations outside the selected grid are not represented.')
        st.info('**What this shows:** Moving colored line segments represent particles advected through a single sampled 10-meter wind-vector field. The movement demonstrates wind direction and relative strength. Playback speed and particle paths are illustrative, not meteorological elapsed time.')
        st.plotly_chart(smoothed_wind_map(wind),width='stretch')
        # HAZARDSCOPE_ASSIGNMENT_CAPTIONS_V1: wind-speed raster
        st.caption('**Sampled wind-speed field:** colored cells encode model wind speed (km/h) on longitude/latitude axes. Missing cells are gaps, not imputed observations. Contours are illustrative interpolations. This is not a risk map.')
        surface=st.radio('Weather density surface',['Wind speed','Sea-level pressure'],horizontal=True)
        st.plotly_chart(wind_field_surface(wind,'speed' if surface=='Wind speed' else 'pressure'),width='stretch')
        nlg.wind(wind,region_choice,rows,cols,particle_count,surface)
        # HAZARDSCOPE_ASSIGNMENT_CAPTIONS_V1: scalar weather field
        st.caption(f'**Weather scalar field:** geographic coordinate plane (longitude x-axis, latitude y-axis); colors encode sampled model {"wind speed in km/h" if surface == "Wind speed" else "mean sea-level pressure in hPa"}. Continuous numeric scale, not a classified choropleth; no spatial interpolation radius, DBSCAN eps or min_samples. Coverage and exclusions follow the finite grid samples selected above; this is a model field rather than station-observed disaster intensity.')
        st.caption('Surface values are sampled current weather-model fields on a longitude/latitude grid; the heatmap is not a physical wind gust warning or a direct measure of hazard risk.')
        l,r,peak=st.columns(3)
        peak.metric('Maximum sampled wind',f'{wind.speed.max():.1f} km/h')
        l.metric('Mean wind in sampled grid',f'{wind.speed.mean():.1f} km/h')
        r.metric('Mean sea-level pressure (sampled)',f'{wind.pressure.mean():.0f} hPa')
        st.caption(f"{len(wind)} weather grid sample locations · last fetch {st.session_state['meta_wind']['fetched_utc']} · sampled model-grid data can be coarser than the displayed lattice. U.S. territories and Alaska/Hawaii are not shown in the national wind grid; choose those individually.")
        with st.expander('Wind field data & request notes'):
            st.dataframe(wind,hide_index=True,width='stretch')
            st.download_button('Download sampled wind grid',wind.to_csv(index=False).encode(),'wind_grid.csv','text/csv')

with t4:
    workspace_header('04', 'Official alerts and tsunami intelligence', 'Official alert records and tsunami context; consult the issuing agency.')
    # HAZARDSCOPE_NWS_INTELLIGENCE_V1: only Tab 03 modified.
    if alerts is not None and st.session_state.get('key_alerts') not in (None, alert_key):
        st.warning('NWS region changed since the last fetch. Fetch NWS warnings again to display alerts for the selected jurisdiction.')
    # HAZARDSCOPE_NWS_BUTTON_TSUNAMI_T4_V1: no stale NWS data or blue empty-state notice.
    if alerts_current is None:
        st.subheader('Active Weather & Tsunami Intelligence')
        if not nws_failed:
            nlg.panel('No matching NWS snapshot is available.',f'Region {region_choice}.','Fetch matching official alerts. Missing data are not a guarantee of safety.')
        st.write('Explore official NWS alerts, warning areas, severity, urgency and expiry for your selected region.')
        st.button('📡 Fetch active NWS alerts', key='haz_nws_fetch_main', type='primary',
                  width='stretch', on_click=request_nws_fetch)
    else:
        render_nws_intelligence(alerts_current, st.session_state.get('meta_alerts'), region_choice)
    render_tsunami_resources()

from src.tsunami_history import render_section as render_historical_tsunami

with t1:
    workspace_header('01', 'Disaster history', 'Explore historical hurricane tracks, tsunami source events, wildfire perimeters, river discharge records, and FEMA administrative declarations. Declaration counts describe administrative actions and do not measure physical hazard intensity.')
    # HAZARDSCOPE_HISTORY_FIVE_BUTTON_AUTOPLAY_V3
    from src.disaster_history_intelligence import render_history_center
    render_history_center(region_choice, tuple(bounds_for(region_choice)) if region_choice != "US" else None, state_name(region_choice) if region_choice != "US" else "United States")

with t5:
    workspace_header('05', 'Cross-source research', 'Compare source definitions, time horizons and coverage before interpreting counts.')
    st.subheader('Cross-source research · compare without conflating')
    st.write('These quantities answer different questions: a USGS event is an earthquake, an NWS record is an active alert, and a FEMA number is a historical disaster declaration. Counts are not directly comparable measures of risk.')
    summary=pd.DataFrame([
        {'Source':'USGS','Measure':'Recent earthquake events','Count':q_count,'Time horizon':f'Past {days} days','Status':query_status('quakes',quake_key)},
        {'Source':'NWS','Measure':'Active alert records','Count':a_count,'Time horizon':'Active at fetch time','Status':query_status('alerts',alert_key)},
        {'Source':'FEMA','Measure':'Distinct declared disasters','Count':f_count,'Time horizon':f'Since {fema_year}, latest ≤1,000 rows','Status':query_status('fema',fema_key)},
    ])
    st.dataframe(summary,hide_index=True,width='stretch')
    nlg.cross(summary,region_choice)
    # HAZARDSCOPE_WEATHER_DYNAMIC_INSIGHTS_V2
    cross_weather = weather if st.session_state.get("key_weather") == weather_key else None
    if weather is not None and cross_weather is None:
        st.caption("Weather query settings changed. Fetch the point forecast again to get the forecast for the new region or duration; previous values are hidden.")
    if cross_weather:
        cur,hour=cross_weather
        st.markdown('#### Point weather at approximate regional center')
        x,y,z=st.columns(3)
        x.metric('10 m wind',str(cur.get('wind_speed_10m','—'))+' km/h')
        y.metric('Sea-level pressure',str(cur.get('pressure_msl','—'))+' hPa')
        z.metric('Air temperature',str(cur.get('temperature_2m','—'))+' °C')
        weather_labels={'wind_speed_10m':'10 m wind speed (km/h)','pressure_msl':'Sea-level pressure (hPa)','temperature_2m':'Air temperature (°C)','wind_gusts_10m':'10 m wind gusts (km/h)','precipitation':'Precipitation (mm)'}
        metric=st.selectbox('Weather time-series metric', list(weather_labels), format_func=weather_labels.get)
        nlg.forecast(hour,metric,weather_labels[metric],forecast_days)
        f=px.line(hour,x='time',y=metric,markers=False,template='plotly_dark',
                  labels={'time':'Forecast time (UTC)',metric:weather_labels[metric]},
                  title='Hourly weather-model forecast at the approximate regional center')
        f.update_traces(line_color='#42e5b7',line_width=3)
        f.update_layout(paper_bgcolor=BG,plot_bgcolor=BG,height=380)
        st.plotly_chart(f,width='stretch')
        # HAZARDSCOPE_CROSS_SOURCE_WEATHER_AUTOPLAY_V1
        from src.weather_timeline_animation import weather_timeline_html
        components.html(weather_timeline_html(hour, metric), height=680, scrolling=False)
        st.caption('These are weather model estimates/forecasts for approximate coordinates, not observations from a regional sensor or a state average.')
    else:
        # HAZARDSCOPE_CROSS_SOURCE_BUTTONS_V1 · Only Cross-source Research UI changes.
        if st.button('🌤 Fetch point forecast', key='haz_cross_fetch_weather',
                     type='primary', width='stretch'):
            def _cross_source_weather():
                current, hourly, metadata = cache_utc_weather(*weather_query)
                return (current, hourly), metadata
            do_fetch('weather', weather_key, _cross_source_weather)
            if (st.session_state.get('data_weather') is not None
                    and st.session_state.get('key_weather') == weather_key):
                st.rerun()
        st.caption('Fetches official Open-Meteo model weather for the currently selected region and forecast duration. Not a sensor observation.')
    st.markdown('#### Responsible interpretation')
    def toggle_interpretation_guide():
        key = 'haz_cross_interpretation_visible'
        st.session_state[key] = not st.session_state.get(key, False)

    guide_visible = bool(st.session_state.get('haz_cross_interpretation_visible', False))
    st.button('📖 Hide Interpretation Guide' if guide_visible else '📖 Show Interpretation Guide',
              key='haz_cross_interpretation_button', width='stretch', on_click=toggle_interpretation_guide)
    if guide_visible:
        st.markdown('''**How to compare these sources responsibly**

- **USGS:** an event is a recorded earthquake in the selected time and geographic query window.
- **NWS:** an event is an active alert record, not a counted disaster or observed impact.
- **FEMA:** a distinct declaration is an administrative record, not a measure of physical hazard strength.
- **Open-Meteo:** wind, pressure and temperature are weather-model outputs, not direct station observations.

Reported counts can change with query bounds, time periods, detection thresholds and reporting practices. These sources use different definitions and denominators, so **do not interpret their raw counts as comparable risk measures**. Population-normalized earthquake rates appear in Tab 03 under Seismic Geography & Population Analysis.''')

if t_ml.open:
    with t_ml:
        from src.ml_comparative_dashboard import render_section
        render_section()

with t6:
    workspace_header('07', 'Methods and evidence', 'Source provenance, limitations and reproducible interpretation.')
    st.subheader('Evidence, source freshness & data quality')
    nlg.methods({name:query_status(name,key) for name,key in [('quakes',quake_key),('alerts',alert_key),('fema',fema_key),('weather',weather_key)]},region_choice)
    st.markdown('''| Source | What this application fetches | Important caveat |
|---|---|---|
| USGS ComCat | Earthquakes from live query API | State filter is a bounding rectangle, not a polygon join; 2,500-record cap |
| NWS Alerts | Active official alerts by area | Active alerts are not observed events; coverage varies |
| FEMA OpenFEMA v2 | Most recent 1,000 declaration-area rows since selected year | National sampling may be incomplete; repeat disaster numbers are deduplicated |
| Open-Meteo | Current model estimates & hourly forecasts; multi-point wind grid | Model samples are not continuous live sensor streaming |
| NOAA/NCEI | Historical tsunami source events from the official NOAA GIS service, cached for 24 hours | Historical source records are separate from active emergency warnings |
''')
    for key in ['quakes','alerts','fema','weather','wind']:
        with st.expander(key.upper()+' · request provenance'):
            meta=st.session_state.get('meta_'+key)
            if meta:st.json(meta)
            else:st.write('Not fetched in this session.')
    st.markdown('**Live emergency notices**: [National Weather Service](https://www.weather.gov/) · [Tsunami.gov](https://www.tsunami.gov/) · [USGS earthquakes](https://earthquake.usgs.gov/)')
    st.caption('Built for exploratory geographic visualization and education. Do not use it as an emergency warning or operational decision system.')

st.divider()
st.caption('HAZARDSCOPE USA · USGS / NWS / FEMA / OPEN-METEO · Source-aware visualization · Educational research only')
