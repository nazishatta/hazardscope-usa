"""Adaptive atmospheric hero: illustrative motion, model-driven state selection."""
import random, math, html
from datetime import datetime, timezone
import requests
import streamlit as st

@st.cache_data(ttl=300, show_spinner=False)
def current_weather(lat, lon):
    try:
        r=requests.get('https://api.open-meteo.com/v1/forecast',params={'latitude':lat,'longitude':lon,'current':'temperature_2m,relative_humidity_2m,pressure_msl,wind_speed_10m,wind_gusts_10m,weather_code,is_day','timezone':'UTC','temperature_unit':'celsius','wind_speed_unit':'kmh','forecast_days':1},timeout=8)
        r.raise_for_status()
        payload=r.json()
        if payload.get('utc_offset_seconds') != 0: return None
        d=dict(payload['current']); d['retrieved']=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        if not fresh(d): return None
        return d
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
        return None

def fresh(d, now=None):
    try:
        t=datetime.fromisoformat(d['time']).replace(tzinfo=timezone.utc)
        age=((now or datetime.now(timezone.utc))-t).total_seconds()
        code=d['weather_code']
        return -900 <= age <= 3600 and isinstance(code,(int,float)) and math.isfinite(code) and code==int(code) and int(code) in CODES
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError): return False

CODES={0:'Clear sky',1:'Mainly clear',2:'Partly cloudy',3:'Overcast',45:'Fog',48:'Rime fog',51:'Light drizzle',53:'Drizzle',55:'Heavy drizzle',56:'Light freezing drizzle',57:'Heavy freezing drizzle',61:'Light rain',63:'Rain',65:'Heavy rain',66:'Light freezing rain',67:'Heavy freezing rain',71:'Light snow',73:'Snow',75:'Heavy snow',77:'Snow grains',80:'Light rain showers',81:'Rain showers',82:'Heavy rain showers',85:'Snow showers',86:'Heavy snow showers',95:'Thunderstorm',96:'Thunderstorm with hail',99:'Thunderstorm with heavy hail'}
def classify(code):
    if code in (95,96,99): phase='storm'
    elif code in (71,73,75,77,85,86): phase='snow'
    elif code in (51,53,55,56,57,61,63,65,66,67,80,81,82): phase='rain'
    else: phase='calm'
    return phase

def value(d,key,unit):
    v=d.get(key)
    return f'{v:.1f} {unit}' if isinstance(v,(int,float)) and math.isfinite(v) else 'Unavailable'


def scene(data):
    if not fresh(data): return "neutral"
    code=int(data['weather_code'])
    phase=classify(code)
    if phase != 'calm': return phase
    if code in (45,48): return 'fog'
    if code==3: return 'cloud'
    if data.get('is_day')==0: return 'night'
    if data.get('is_day')==1: return 'sun' if code in (0,1,2) else 'cloud'
    return 'cloud'

CSS = """<style>
.stApp{background:radial-gradient(ellipse at 90% 0%,#163b49,transparent 52%),#080c15}
.hs-v2{position:relative;isolation:isolate;overflow:hidden;border:1px solid #487387;border-radius:22px;background:#10263a;color:#f1f8ff;padding:clamp(14px,2vw,26px);box-shadow:0 10px 32px #0004}
.hs-v2 h1{font-size:clamp(28px,3.6vw,48px)!important;line-height:1.08!important;color:#f1f8ff!important;margin:4px 0!important;padding:0!important;letter-spacing:-1.5px}
.hs-v2 p{margin:4px 0!important;color:#dcebf6!important;line-height:1.4!important}
.hs-v2 .intro{max-width:78ch;font-size:.9rem}.hs-v2 .kicker{font-size:11px;letter-spacing:.16em;font-weight:800;color:#49e2cd}
.hs-scene{position:absolute;inset:0;z-index:-3;overflow:hidden;pointer-events:none;background:linear-gradient(135deg,#163a58,#102238 60%,#153d50)}
.hs-scene.sun{background:radial-gradient(ellipse at 85% 17%,#c88d3b 0%,#356781 30%,#15334f 65%,#101f31)}
.hs-scene.night{background:linear-gradient(150deg,#091228,#244563)}
.hs-scene.rain{background:linear-gradient(145deg,#213d52,#38586e,#0b233b)}
.hs-scene.storm{background:radial-gradient(ellipse at 82% 14%,#665e91,#254663 30%,#101c32 70%)}
.hs-scene.snow{background:linear-gradient(145deg,#263e5b,#7194ac,#213a55)}
.hs-scene.wind{background:linear-gradient(145deg,#18354e,#286b77,#0d2943)}
.hs-scene.fog,.hs-scene.cloud{background:linear-gradient(145deg,#1e334b,#627f91,#25394f)}
.hs-shade2{position:absolute;inset:0;z-index:-1;background:linear-gradient(90deg,#071522ed 0%,#071522d4 43%,#07152255 100%);pointer-events:none}
.hs-terrain{position:absolute;bottom:0;left:0;width:100%;height:38%;opacity:.8;background:#0c2433;clip-path:polygon(0 50%,9% 32%,18% 51%,29% 16%,39% 45%,50% 28%,58% 58%,70% 22%,80% 39%,90% 5%,100% 28%,100% 100%,0 100%)}
.hs-terrain.back{height:54%;background:#4c8190;opacity:.35;transform:scaleX(-1)}
.hs-orb{position:absolute;right:12%;top:8%;width:86px;aspect-ratio:1;border-radius:50%;background:#fff0a2;box-shadow:0 0 30px 10px #ffd66c,0 0 100px 40px #ffba5555}
.hs-rays{position:absolute;inset:-75px;border-radius:50%;background:repeating-conic-gradient(from 0deg,transparent 0deg 13deg,#ffdc7e55 15deg 19deg,transparent 22deg 30deg);mask-image:radial-gradient(circle,transparent 25%,#000 36%,transparent 70%);animation:hsRotate2 24s linear infinite}
.hs-orb.moon{background:#e6efff;box-shadow:0 0 28px #c3d8ff99,0 0 85px #b6caff44;width:62px}
@keyframes hsRotate2{to{transform:rotate(360deg)}}
.hs-cloud2{position:absolute;width:58%;height:25%;border-radius:50%;background:radial-gradient(ellipse,#b4d0dc66,transparent 70%);filter:blur(12px);animation:hsCloud2 13s ease-in-out infinite alternate}
.fog .hs-cloud2{width:85%;background:radial-gradient(ellipse,#c8dce494,transparent 72%)}
.storm .hs-cloud2{background:radial-gradient(ellipse,#06101ed9,transparent 73%)}
@keyframes hsCloud2{to{transform:translateX(17%) scale(1.12)}}
.hs-particle2{position:absolute;display:block;animation-timing-function:linear;animation-iteration-count:infinite}
.hs-drop2{top:-16%;width:1.6px;background:linear-gradient(transparent,#cbeeff);animation-name:hsFall2}
@keyframes hsFall2{from{transform:translate(0,-20px) rotate(20deg)}to{transform:translate(-180px,700px) rotate(20deg)}}
.hs-flake2{top:-10%;border-radius:50%;background:#f3faff;box-shadow:0 0 5px #c7ecff;animation-name:hsSnow2}
@keyframes hsSnow2{0%{transform:translate(0,-20px)}50%{transform:translate(45px,320px)}100%{transform:translate(-25px,700px)}}
.hs-flow2{left:-35%;height:26px;border-top:2px solid #63e5db;border-radius:50%;animation-name:hsFlow2}
@keyframes hsFlow2{to{transform:translateX(170vw)}}
.hs-star2{border-radius:50%;background:#e2eeff;animation:hsTwinkle2 5s ease-in-out infinite alternate}
@keyframes hsTwinkle2{to{opacity:.2;transform:translateX(6px)}}
.hs-bolt2{position:absolute;right:7%;top:4%;width:23%;height:59%;opacity:0;animation:hsBolt2 16s linear infinite;filter:drop-shadow(0 0 5px #b8c9ff)}
@keyframes hsBolt2{0%,35%,41%,100%{opacity:0}37%{opacity:.55}39%{opacity:.15}}
.hs-cycle2 .hs-scene{--hs-scene-active:no;opacity:0;animation:hsCycle2 32s linear infinite;animation-delay:var(--delay)}
/* Keep the existing crossfade, but park scene effects while fully hidden.
   The bolt uses the shared cycle clock so its flash stays in the storm phase. */
@keyframes hsCycle2{
  0%,22%,100%{opacity:1;--hs-scene-active:yes}
  25%,97%{opacity:0;--hs-scene-active:yes}
  25.01%,96.99%{opacity:0;--hs-scene-active:no}
}
@container style(--hs-scene-active:no){
  .hs-cycle2 .hs-scene :not(.hs-bolt2){animation-play-state:paused}
}
.hs-cycle2 .hs-bolt2{animation-duration:32s;animation-delay:0s;animation-name:hsCycleBolt2}
@keyframes hsCycleBolt2{0%,56%,62%,100%{opacity:0}58%{opacity:.55}60%{opacity:.1}}
.hs-metrics2{display:flex;flex-wrap:wrap;align-items:center;gap:7px 14px;border:1px solid #65c2ce80;border-radius:14px;padding:8px 10px;margin-top:8px;background:#0b293ce8;box-shadow:inset 0 0 20px #36d7cf14,0 5px 18px #0003}
.hs-metric2{flex:1 1 78px;min-width:0}.hs-metric2.place{flex:2 1 165px}.hs-metric2 strong{display:block;font-size:clamp(14px,1.45vw,19px);color:#f2faff;line-height:1.3}.hs-metric2 small{font-size:11px;color:#c5dce9}.hs-note2{font-size:12px!important;color:#c7dce9!important;overflow-wrap:anywhere}.hs-v2.still .hs-scene,.hs-v2.still .hs-scene *{animation:none!important}.hs-v2.still .hs-bolt2{display:none}
.hs-reduced-note{display:none}
@media(prefers-reduced-motion:reduce){.hs-v2:not(.still) .hs-motion-note{display:none}.hs-v2:not(.still) .hs-reduced-note{display:inline}.hs-v2 .hs-scene,.hs-v2 .hs-scene *{animation:none!important}.hs-v2 .hs-bolt2{display:none}.hs-cycle2 .hs-scene:first-child{opacity:1}.hs-cycle2 .hs-scene:not(:first-child){opacity:0}}
</style>"""

def layer(name,delay=None,wind=False,static=False):
    rng=random.Random(42); parts=[]
    if name in ('sun','night'):
        parts.append('<div class="hs-orb'+(' moon' if name=='night' else '')+'">'+('<div class="hs-rays"></div>' if name=='sun' else '')+'</div>')
    for i in range(5 if name!='fog' else 8):
        parts.append(f'<div class="hs-cloud2" style="top:{i*15-8}%;left:{rng.randint(15,70)}%;animation-delay:-{i*2}s"></div>')
    parts.extend(['<div class="hs-terrain back"></div>','<div class="hs-terrain"></div>'])
    for kind,count in ([('drop',155 if name=='storm' else 110)] if name in ('rain','storm') else [('flake',85)] if name=='snow' else [('star',50)] if name=='night' else [] ) + ([('flow',24)] if wind or name in ('wind','storm') else []):
        if static and kind!='star':
            continue
        for i in range(count):
            x=rng.uniform(0,125); y=rng.uniform(0,100); a=rng.uniform(.28,.8)
            if kind=='drop': style=f'left:{x:.2f}%;height:{rng.uniform(18,45):.1f}px;opacity:{a:.2f};animation-duration:{rng.uniform(.6,1.4):.2f}s;animation-delay:-{rng.uniform(0,1.4):.2f}s'
            elif kind=='flake':
                size=rng.uniform(2,6);style=f'left:{x:.2f}%;width:{size:.1f}px;height:{size:.1f}px;opacity:{a:.2f};animation-duration:{rng.uniform(5,10):.2f}s;animation-delay:-{rng.uniform(0,10):.2f}s'
            elif kind=='flow': style=f'top:{y:.2f}%;width:{rng.uniform(100,300):.1f}px;opacity:{a:.2f};animation-duration:{rng.uniform(3,7):.2f}s;animation-delay:-{rng.uniform(0,7):.2f}s'
            else: style=f'left:{x%100:.2f}%;top:{y*.7:.2f}%;width:2px;height:2px;opacity:{a:.2f};animation-delay:-{rng.uniform(0,5):.2f}s'
            parts.append(f'<i class="hs-particle2 hs-{kind}2" style="{style}"></i>')
    if name=='storm': parts.append('<svg class="hs-bolt2" viewBox="0 0 180 230" fill="none" aria-hidden="true"><path d="M110 0L77 55 105 61 56 126 83 115 32 220M77 55L30 79 9 124M105 61L141 96 167 111M56 126L20 149" stroke="#dce4ff" stroke-width="2" stroke-linejoin="round"/></svg>')
    return f'<div class="hs-scene {name}" aria-hidden="true"'+(f' style="--delay:{delay}s"' if delay is not None else '')+'>'+''.join(parts)+'</div>'

def render_header(enabled, mode="Live Model Weather", lat=0., lon=0., location="Reference location"):
    national=location.startswith('United States reference point')
    cycle=mode=='Atmospheric Cycle' or (national and mode=='Live Model Weather')
    static=not enabled or mode=='Static Background'
    data=None if national else current_weather(lat,lon)
    valid=fresh(data)
    actual=scene(data)
    wind=data.get('wind_speed_10m') if valid else None
    windy=isinstance(wind,(int,float)) and math.isfinite(wind) and wind>=25
    if cycle and not static:
        layers=''.join(layer(name,-((32-i*8)%32)) for i,name in enumerate(('rain','snow','storm','wind')))
    else:
        layers=layer('neutral' if static and cycle else actual, wind=windy and not static, static=static)
    if national:
        info='<div class="hs-metrics2"><div class="hs-metric2 place"><strong>United States · broad region</strong><small>Select a state or territory to display its reference-point weather.</small></div></div>'
        timestamp='Static national background.' if static else (
            '<span class="hs-motion-note">Illustrative national atmospheric cycle.</span>'
            '<span class="hs-reduced-note">Static national background (reduced motion).</span>'
            ' No national weather observation.'
        )
    elif valid:
        condition=CODES[int(data['weather_code'])]
        vals=[(html.escape(location),f'{lat:.2f}°, {lon:.2f}°'),(value(data,'temperature_2m','°C'),condition),(value(data,'wind_speed_10m','km/h'),'Wind'),(value(data,'wind_gusts_10m','km/h'),'Gusts'),(value(data,'relative_humidity_2m','%'),'Humidity'),(value(data,'pressure_msl','hPa'),'Pressure')]
        info='<div class="hs-metrics2">'+''.join(f'<div class="hs-metric2{" place" if i==0 else ""}"><strong>{v}</strong><small>{label}</small></div>' for i,(v,label) in enumerate(vals))+'</div>'
        timestamp='Open-Meteo · model-derived reference-point conditions, not station observations · Valid '+html.escape(data['time'])+' UTC · Retrieved '+html.escape(data['retrieved'])+' UTC'
        motion_note='Illustrative atmospheric cycle.' if cycle else 'Illustrative weather motion.'
        if static:
            motion_note='Static background.'
        timestamp+= f'<span class="hs-motion-note"> · {motion_note}</span>'
        if not static:
            timestamp+=' <span class="hs-reduced-note">· Static background (reduced motion).</span>'
    else:
        info='<div class="hs-metrics2">Current model weather unavailable or stale. No simulated values substituted.</div>'
        timestamp='Open-Meteo · No current weather classification available.'
        if static:
            timestamp+=' · Static background.'
        elif cycle:
            timestamp+=' <span class="hs-motion-note">· Illustrative cycle only.</span>'
            timestamp+=' <span class="hs-reduced-note">· Static background (reduced motion).</span>'
    klass='hs-v2'+(' hs-cycle2' if cycle and not static else '')+(' still' if static else '')
    content='<div class="kicker">EARTH SYSTEMS / DATA INTELLIGENCE / USA</div><h1>HazardScope USA</h1><p><strong>Natural hazard research observatory</strong></p><p class="intro">Explore earthquake records, official warnings, disaster declarations, model weather and historical machine-learning diagnostics.</p>'
    st.markdown(CSS+f'<section class="{klass}">'+layers+'<div class="hs-shade2" aria-hidden="true"></div>'+content+info+'<p class="hs-note2">'+timestamp+'</p></section>',unsafe_allow_html=True)

@st.fragment(run_every='5m')
def render_live_header(enabled, mode, lat, lon, location):
    render_header(enabled,mode,lat,lon,location)
