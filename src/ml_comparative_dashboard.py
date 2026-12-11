"""Comparative seismic research workspace. All inference runs through FastAPI."""
from src import adaptive_nlg as nlg
from pathlib import Path
import hashlib
import json
from urllib.parse import urlsplit, urlunsplit

from shared.inference_contracts import (
    ComparativeModels, SurfaceRequest, validate_activation, validate_comparison, validate_surface,
)
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
AE = ROOT / 'artifacts/autoencoder_v01/reference'
IF = ROOT / 'artifacts/reference_v04_versioned'
SOURCE = ROOT / 'data/reference_v04/earthquake_only_4019.csv'
SHA = 'd71210cfa4efda3f9e91cab7d75a1e3091113fb245d7b9c738d9eeb391e31797'
MODELS = ['Isolation Forest', 'PCA', 'Autoencoder']
FLAGS = ['flagged', 'pca_flagged', 'ae_flagged_42']
COLORS = ['#60a5fa','#e9bc72','#34e3c0']
CAUTION = 'Historical novelty is not earthquake danger, a forecast, or a probability of harm.'

def api_url():
    value = os.getenv('COMPARATIVE_API_URL')
    if not value:
        try: value = st.secrets.get('COMPARATIVE_API_URL')
        except FileNotFoundError: pass
    from src.ml_intelligence import get_api_url
    return str(value or get_api_url()).rstrip('/')

def request(path, payload=None):
    url = api_url()+path
    r = requests.get(url, timeout=(3,8)) if payload is None else requests.post(url,json=payload,timeout=(3,30))
    r.raise_for_status()
    return r.json()

def current_models():
    return ComparativeModels.model_validate(request('/models'))


def live_signature(key, payload, models):
    signature = (api_url(), payload, models.model_dump())
    saved = st.session_state.get(key)
    if saved and saved[0] != signature:
        st.session_state.pop(key, None)
    return signature


def surface_endpoint():
    parts = urlsplit(api_url())
    return urlunsplit((parts.scheme, parts.netloc.rsplit('@', 1)[-1], parts.path + '/predict/surface', '', ''))


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def require(ok, message):
    if not ok: raise ValueError(message)

@st.cache_data(show_spinner=False)
def load_data(stamps):
    report=json.loads((AE/'evaluation_report.json').read_text())
    meta=json.loads((IF/'diagnostics.metadata.json').read_text())
    require(digest(SOURCE)==SHA==report['dataset_sha256']==meta['source_csv_sha256'],'Source checksum mismatch')
    require(meta['model_version']=='seismic-novelty-v0.4','Incorrect Isolation Forest version')
    require(digest(IF/'diagnostics.csv')==meta['derived_csv_sha256'],'Isolation Forest diagnostics checksum mismatch')
    a=pd.read_csv(AE/'reconstruction_scores.csv'); b=pd.read_csv(IF/'diagnostics.csv'); src=pd.read_csv(SOURCE)
    require(len(a)==len(b)==len(src)==4019 and a.id.is_unique and b.id.is_unique and src.id.is_unique,'Unexpected catalog size or duplicate IDs')
    require(set(a.id)==set(b.id)==set(src.id),'Catalog IDs do not match')
    for other in (b,src):
        aligned=other.set_index('id').loc[a.id]
        for k in ['magnitude','depth_km','lat','lon']:
            require(np.allclose(a[k],aligned[k],rtol=0,atol=1e-9),'Measurement mismatch: '+k)
        require(np.array_equal(pd.to_datetime(a.time,utc=True,format='mixed').to_numpy(),pd.to_datetime(aligned.time,utc=True,format='mixed').to_numpy()),'Timestamp mismatch')
    d=a.merge(b[['id','anomaly_score','reference_score_percentile','flagged','source_url','split']].rename(columns={'split':'if_split'}),on='id',validate='one_to_one')
    for k in FLAGS+[f'ae_flagged_{s}' for s in range(43,47)]:
        v=d[k].astype(str).str.lower().map({'true':True,'false':False}); require(v.notna().all(),'Invalid flag: '+k); d[k]=v.astype(bool)
    d['time']=pd.to_datetime(d.time,utc=True,format='mixed'); d['year']=d.time.dt.year
    require((d.split.eq('holdout')==d.if_split.eq('Holdout')).all(),'Split mismatch')
    require(d.split.value_counts().to_dict()=={'fit':2983,'holdout':753,'internal_validation':283},'Unexpected splits')
    thresholds=[float(meta['threshold']),report['pca']['threshold'],next(r['threshold'] for r in report['autoencoder_runs'] if r['seed']==42)]
    for k,f,t in zip(['anomaly_score','pca_score','ae_score_42'],FLAGS,thresholds):
        require(np.isfinite(d[k]).all() and (d[k].ge(t)==d[f]).all(),'Score/flag mismatch: '+k)
    h=d[d.split=='holdout']; require(h[FLAGS].sum().tolist()==[85,58,64],'Holdout count mismatch')
    d['votes']=d[FLAGS].sum(axis=1); d['pattern']=d[FLAGS].apply(lambda r:' + '.join(n for n,f in zip(MODELS,r) if f) or 'None',axis=1)
    history=pd.read_csv(AE/'training_history.csv')
    require(set(history.seed)==set(range(42,47)) and np.isfinite(history[['fit_loss','validation_loss']]).all().all(),'Invalid training history')
    return d,history,report,meta

def plot(fig):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='#101828',font_color='#e9f1ff',margin=dict(l=45,r=35,t=65,b=85),legend=dict(orientation='h',y=-0.16),font=dict(size=14))
    st.plotly_chart(fig,width='stretch')

def download(d,key):
    st.download_button('Download displayed records (CSV)',d.to_csv(index=False).encode(),file_name='hazardscope_'+key+'.csv',mime='text/csv',key='cmp_download_'+key)

def overview(d,h):
    st.subheader('What makes a recorded earthquake unusual?')
    nlg.model_events(h,'2023–2024 holdout','Fixed historical cohort; global live filters do not apply.')
    st.write('Three unsupervised methods examine magnitude and reported depth in a fixed California-area bounding box. We compare their descriptions of unusual measurements, not their ability to predict future earthquakes.')
    for c,label,value in zip(st.columns(4),['Historical records','Development records','Temporal holdout','All three flagged'],[len(d),len(d)-len(h),len(h),int(h.votes.eq(3).sum())]): c.metric(label,f'{value:,}')
    annual=d.groupby('year').size().reset_index(name='observations'); plot(px.bar(annual,x='year',y='observations',text_auto=True,title='Catalog observations by year'))
    st.write('The annual counts reflect the selected catalog and its coverage, not a uniform measure of seismic hazard. The 2023–2024 holdout was excluded from model fitting and threshold calibration.')
    rates=pd.DataFrame({'Model':MODELS,'Flagged':[int(h[f].sum()) for f in FLAGS]}); rates['Share (%)']=100*rates.Flagged/len(h); rates['Label']=[f'{n}/{len(h)} · {p:.2f}%' for n,p in zip(rates.Flagged,rates['Share (%)'])]
    plot(px.bar(rates,x='Model',y='Share (%)',text='Label',color='Model',color_discrete_sequence=COLORS,title='Holdout novelty flag rates (2023–2024)'))
    st.write('Different model families identify different unusual feature combinations. A higher flag rate is not evidence of higher accuracy.')
    st.dataframe(rates.drop(columns='Label').round(2),hide_index=True,width='stretch')
    any_count=int(h.votes.gt(0).sum()); all_count=int(h.votes.eq(3).sum())
    st.markdown('#### The central finding: agreement can hide disagreement')
    st.write(f'{any_count} of {len(h)} holdout records were flagged by at least one method, but only {all_count} by all three. The remaining {any_count-all_count} flagged records expose differences between model definitions of novelty. Explore these cases in Model reliability.')
    st.caption('Isolation Forest fit: 2018–2022. PCA and neural fitting: 2018–2021; neural early stopping: 2022. All three thresholds use 2018–2022 development scores. Different fitting protocols limit direct comparisons.')

def analyzer(d):
    st.subheader('Live comparative inference')
    mode=st.radio('Input source',['Hypothetical measurements','Historical catalog event'],horizontal=True,key='cmp_input_mode')
    event=None
    if mode.startswith('Historical'):
        eid=st.selectbox('USGS event ID',d.id.tolist(),key='cmp_event'); event=d[d.id==eid].iloc[0]; mag=float(event.magnitude); depth=float(event.depth_km); st.write(f'Magnitude {mag:.2f} · reported depth {depth:.2f} km'); st.caption('Frozen historical catalog measurements; not a fresh USGS verification.')
    else:
        c1,c2=st.columns(2); mag=c1.number_input('Magnitude',-2.,10.,5.35,0.01,key='cmp_mag'); depth=c2.number_input('Reported depth (km)',-20.,750.,30.63,0.01,key='cmp_depth')
        st.caption('Hypothetical measurements entered for model scoring.')
    payload={'magnitude':mag,'depth_km':depth,'reference_region':'california_bbox','event_id':None if event is None else str(event.id)}
    try: models=current_models()
    except Exception: st.session_state.pop('cmp_result',None); st.error('Comparative API unavailable. Start the unified API on port 8000 or check API_URL. Historical sections remain available.'); return
    sig=live_signature('cmp_result', payload, models)
    if st.button('Compare trained models',type='primary',key='cmp_predict'):
        st.session_state.pop('cmp_result',None)
        try:
            result = validate_comparison(request('/predict/compare', payload), payload, models)
            st.session_state['cmp_result'] = (sig, result)
        except Exception: st.error('Comparison failed. Check API and input values.')
    saved=st.session_state.get('cmp_result')
    if not saved or saved[0]!=sig:
        nlg.panel('No verified prediction for the current input.',f'Magnitude {mag:.2f}; depth {depth:.2f} km.','Run comparison before interpreting novelty. Earlier results are not reused for changed inputs.')
    if not saved or saved[0]!=sig: st.session_state.pop('cmp_result',None); return
    r=saved[1]; i=r['isolation_forest']; a=r['autoencoder']
    nlg.comparison(i,a,mag,depth)
    for col,n,v in zip(st.columns(2),[MODELS[0],MODELS[2]],[i,a]):
        col.metric(n+' reference percentile',f"{v['reference_score_percentile']:.2f}"); col.write('Above threshold' if v['classification']=='unusual_in_reference' else 'Below threshold'); col.caption(f"Score {v['anomaly_score']:.5f} · threshold {v['threshold']:.5f}")
    for warning in r.get('scope_warnings', []): st.warning(warning)
    if mag<d.magnitude.min() or mag>d.magnitude.max() or depth<d.depth_km.min() or depth>d.depth_km.max(): st.warning('Input outside the observed catalog feature range. Interpret extrapolation cautiously.')
    err=pd.DataFrame({'Feature':['Magnitude','Log depth'],'Standardized squared error':a['standardized_squared_errors']}); plot(px.bar(err,x='Feature',y='Standardized squared error',text_auto='.3f',title='Autoencoder reconstruction error by feature'))
    st.dataframe(pd.DataFrame({'Feature':['Magnitude','log(1 + clipped depth)'],'Input':[mag,np.log1p(max(depth,0))],'Reconstructed':[a['reconstructed_magnitude'],a['reconstructed_log_depth']]}),hide_index=True,width='stretch')
    total=sum(a['standardized_squared_errors'])
    if total>0:
        share=100*a['standardized_squared_errors'][0]/total
        st.write(f'Magnitude contributes {share:.1f}% of the standardized squared reconstruction error; transformed depth contributes {100-share:.1f}%. These contributions explain this reconstruction score, not earthquake causation.')
    st.caption('Reconstruction differences explain the score, not physical causes. Percentiles are empirical score ranks, not confidence probabilities.')
    st.download_button('Download live comparison',json.dumps(r,indent=2),file_name='comparison.json',mime='application/json')

def spatial(d,h):
    st.subheader('Where do model disagreements occur?')
    pool=st.radio('Population',['Holdout','All catalog records'],horizontal=True,key='cmp_spatial_pool'); q=h.copy() if pool=='Holdout' else d.copy()
    years=st.slider('Recorded years',int(q.year.min()),int(q.year.max()),(int(q.year.min()),int(q.year.max())),key='cmp_years'); q=q[q.year.between(*years)]
    votes=st.multiselect('Number of models flagging an event',[0,1,2,3],default=[0,1,2,3],key='cmp_votes'); q=q[q.votes.isin(votes)].copy()
    nlg.model_events(q,pool,f'Years {years[0]}–{years[1]}; selected model-vote counts {votes}.')
    if q.empty: st.info('No events match these filters.'); return
    st.caption(f'{len(q):,} observations. Geographic positions are recorded epicenters, not risk estimates. Larger markers indicate more models flagging an event.')
    for col,v in zip(st.columns(4),range(4)): col.metric(f'{v} models flagging',int(q.votes.eq(v).sum()))
    st.caption('Map legend: 0 = muted blue-gray, 1 = blue, 2 = amber, 3 = teal. Marker sizes also increase with model count.')
    palette=[[100,135,170,165],[96,165,250,220],[233,188,114,230],[52,227,192,250]]; q['rgba']=[palette[int(v)] for v in q.votes]; q['radius']=700+q.votes*700
    layer=pdk.Layer('ScatterplotLayer',q[['id','lat','lon','magnitude','depth_km','votes','radius','rgba']],get_position='[lon, lat]',get_fill_color='rgba',get_radius='radius',radius_min_pixels=3,radius_max_pixels=15,pickable=True)
    st.pydeck_chart(pdk.Deck(layers=[layer],initial_view_state=pdk.ViewState(latitude=float(q.lat.mean()),longitude=float(q.lon.mean()),zoom=5,pitch=0),map_style='https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',tooltip={'text':'USGS: {id}\nMagnitude: {magnitude}\nDepth (km): {depth_km}\nModels flagging: {votes}'}))
    q['model count']=q.votes.astype(str); q['vertical coordinate']=-q.depth_km
    fig=px.scatter_3d(q,x='lon',y='lat',z='vertical coordinate',color='model count',symbol='model count',category_orders={'model count':['0','1','2','3']},color_discrete_map={'0':'#6487aa','1':'#60a5fa','2':'#e9bc72','3':'#34e3c0'},hover_name='id',hover_data=['magnitude','depth_km'],labels={'lon':'Longitude (°)','lat':'Latitude (°)','vertical coordinate':'−Depth (km)'},title='3D reported hypocenters (mixed units; not physical scale)'); fig.update_traces(marker_size=4); fig.update_layout(height=680,scene=dict(aspectmode='manual',aspectratio=dict(x=1.15,y=1,z=.65),camera=dict(eye=dict(x=1.45,y=1.45,z=.95))),legend=dict(traceorder='normal')); plot(fig)
    st.caption('Depth plotted downward. Longitude/latitude and depth use different units and visual scales; negative reported depths remain in the catalog.')
    event=st.selectbox('Inspect filtered event',q.id.tolist(),key='cmp_spatial_event'); st.dataframe(q[q.id==event][['id','time','magnitude','depth_km','pattern','source_url']],hide_index=True,width='stretch'); download(q.drop(columns=['rgba','radius']), 'spatial')
    from src.historical_chronology import render as render_chronology
    render_chronology(q)


def laboratory(d,history,report):
    activation_lab(d)
    st.subheader('Neural network laboratory')
    st.write('The autoencoder compresses two standardized features into one latent coordinate, then reconstructs the input. Large reconstruction errors can indicate unusual combinations relative to the reference catalog.')
    nodes=[2,8,1,8,2]; fig=go.Figure()
    coords=[[(i,(j-(n-1)/2)) for j in range(n)] for i,n in enumerate(nodes)]
    for left,right in zip(coords[:-1],coords[1:]):
        xx=[]; yy=[]
        for x,y in left:
            for u,v in right: xx.extend([x,u,None]); yy.extend([y,v,None])
        fig.add_trace(go.Scatter(x=xx,y=yy,mode='lines',line=dict(color='rgba(96,165,250,.23)',width=1),hoverinfo='skip',showlegend=False))
    for i,pts in enumerate(coords): fig.add_trace(go.Scatter(x=[x for x,y in pts],y=[y for x,y in pts],mode='markers',marker=dict(size=16,color='#34e3c0' if i==2 else '#60a5fa'),showlegend=False,hoverinfo='skip'))
    fig.update_layout(height=300,xaxis=dict(tickvals=list(range(5)),ticktext=['Input 2','Encoder 8','Latent 1','Decoder 8','Output 2'],fixedrange=True),yaxis=dict(visible=False,fixedrange=True),title='Trained architecture (connectivity schematic, not activation values)'); plot(fig)
    seed=st.selectbox('Training seed',list(range(42,47)),key='cmp_seed'); hist=history[history.seed==seed].sort_values('epoch'); epoch=st.slider('Reveal training through epoch',1,int(hist.epoch.max()),int(hist.epoch.max()),key=f'cmp_epoch_{seed}'); shown=hist[hist.epoch<=epoch].melt('epoch',value_vars=['fit_loss','validation_loss'],var_name='Series',value_name='MSE'); shown['Series']=shown.Series.map({'fit_loss':'Training loss','validation_loss':'Validation loss'}); plot(px.line(shown,x='epoch',y='MSE',color='Series',line_dash='Series',markers=True,labels={'epoch':'Epoch','MSE':'Mean squared reconstruction error'},color_discrete_sequence=['#60a5fa','#e9bc72'],title='Recorded training and validation loss'))
    speed=st.select_slider('Playback speed (epochs/sec)',options=[1,2,5,10,20],value=5,key='cmp_play_speed')
    if st.checkbox('Show recorded learning animation',key='cmp_animate_learning'):
        animation=go.Figure()
        for k,name,color,dash in [('fit_loss','Training loss','#60a5fa','solid'),('validation_loss','Validation loss','#e9bc72','dash')]:
            animation.add_trace(go.Scatter(x=hist.epoch.iloc[:1],y=hist[k].iloc[:1],name=name,mode='lines+markers',line=dict(color=color,dash=dash)))
        animation.frames=[go.Frame(name=str(e),data=[go.Scatter(x=hist.epoch.iloc[:e],y=hist[k].iloc[:e]) for k in ['fit_loss','validation_loss']],traces=[0,1]) for e in range(1,len(hist)+1)]
        animation.update_layout(height=440,title='Recorded training playback',xaxis=dict(title='Epoch',range=[1,max(2,int(hist.epoch.max()))]),yaxis=dict(title='Mean squared error',range=[0,float(hist[['fit_loss','validation_loss']].max().max())*1.05]),updatemenus=[dict(type='buttons',x=0,y=1.15,buttons=[dict(label='Play',method='animate',args=[None,dict(frame=dict(duration=int(1000/speed),redraw=False),transition=dict(duration=0),fromcurrent=True)]),dict(label='Pause',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))])])],sliders=[dict(active=0,currentvalue=dict(prefix='Epoch: '),steps=[dict(label=str(e),method='animate',args=[[str(e)],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))]) for e in range(1,len(hist)+1)])])
        plot(animation)
        st.caption('Playback reveals saved epoch measurements; it does not retrain the network. Change the speed before pressing Play.')
    best=next(r for r in report['autoencoder_runs'] if r['seed']==seed); st.caption(f"Best validation epoch: {best['best_epoch']}. Seed 42 was preselected for live inference. Epoch scrubbing shows recorded training, not live retraining.")
    nlg.training(hist,seed,epoch,best,speed)
    q=d[d.split=='holdout'].copy(); q['AE flag']=q.ae_flagged_42.map({True:'Above threshold',False:'Below threshold'}); plot(px.scatter(q,x='latent_1',y='ae_score_42',color='AE flag',symbol='AE flag',hover_name='id',labels={'latent_1':'Learned latent coordinate (unitless)','ae_score_42':'Reconstruction MSE'},color_discrete_map={'Above threshold':'#e9bc72','Below threshold':'#60a5fa'},title='Primary model latent coordinate and reconstruction error')); st.caption('One-dimensional learned representation; latent coordinate has no physical depth or location meaning.')
    download(hist,'history')

def reliability(h,report):
    st.subheader('Agreement does not establish accuracy')
    pattern=h.groupby('pattern').size().sort_values().reset_index(name='Observations'); plot(px.bar(pattern,x='Observations',y='pattern',orientation='h',text_auto=True,title='Which models flagged each holdout record?')); st.dataframe(pattern,hide_index=True,width='stretch')
    rows=[]
    for j in range(3):
        for k in range(j+1,3):
            a,b=h[FLAGS[j]],h[FLAGS[k]]; rows.append({'Pair':MODELS[j]+' / '+MODELS[k],'Agreement (%)':100*(a==b).mean(),'Both flagged':int((a&b).sum()),'Flagged-set overlap (%)':100*(a&b).sum()/(a|b).sum()})
    st.dataframe(pd.DataFrame(rows).round(2),hide_index=True,width='stretch')
    st.markdown('#### Connected disagreement explorer')
    choice=st.selectbox('Exact model intersection', ['All holdout records']+pattern.pattern.tolist(),key='cmp_intersection')
    selected=h if choice=='All holdout records' else h[h.pattern==choice]
    nlg.model_events(selected,'selected holdout intersection',f'Intersection: {choice}; denominator {len(h)} holdout records.')
    st.write(f'{len(selected)} of {len(h)} holdout observations ({100*len(selected)/len(h):.2f}%). Both plots and the table below use this same selection.')
    if not selected.empty:
        q=selected.copy(); q['radius']=1000
        layer=pdk.Layer('ScatterplotLayer',q[['id','lat','lon','magnitude','depth_km','radius']],get_position='[lon,lat]',get_fill_color=[52,227,192,220],get_radius='radius',radius_min_pixels=5,pickable=True)
        st.pydeck_chart(pdk.Deck(layers=[layer],initial_view_state=pdk.ViewState(latitude=float(q.lat.mean()),longitude=float(q.lon.mean()),zoom=5),map_style='https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',tooltip={'text':'USGS: {id}\nMagnitude: {magnitude}\nDepth: {depth_km} km'}))
        plot(px.scatter(q,x='magnitude',y='depth_km',hover_name='id',color='pattern',symbol='pattern',labels={'magnitude':'Reported magnitude','depth_km':'Reported depth (km)','pattern':'Model intersection'},title='Selected observations in feature space'))
        st.dataframe(q[['id','time','magnitude','depth_km','pattern','source_url']],hide_index=True,width='stretch')
        download(q,'intersection')
    st.markdown('#### Threshold sensitivity — exploratory only')
    score_col=st.selectbox('Model score',['anomaly_score','pca_score','ae_score_42'],format_func=lambda x:dict(zip(['anomaly_score','pca_score','ae_score_42'],MODELS))[x],key='cmp_sensitivity_model')
    # The holdout distribution is used only for a descriptive sensitivity display, never to calibrate a replacement model.
    grid=np.linspace(float(h[score_col].min()),float(h[score_col].max()),60)
    sensitivity=pd.DataFrame({'Hypothetical score cutoff':grid,'Holdout flagged (%)':[100*h[score_col].ge(t).mean() for t in grid]})
    fig=px.line(sensitivity,x='Hypothetical score cutoff',y='Holdout flagged (%)',title='How the flag rate changes with the cutoff')
    fixed={'anomaly_score':.6075372471548581,'pca_score':report['pca']['threshold'],'ae_score_42':next(r['threshold'] for r in report['autoencoder_runs'] if r['seed']==42)}[score_col]
    nlg.sensitivity(h,score_col,dict(zip(['anomaly_score','pca_score','ae_score_42'],MODELS))[score_col],fixed)
    fig.add_vline(x=fixed,line_dash='dash',line_color='#e9bc72',annotation_text='Fixed reference cutoff'); fig.update_yaxes(range=[0,100]); plot(fig)
    st.caption('Sensitivity display only. The original development-defined cutoff remains unchanged; holdout outcomes must not be used to tune it.')
    seeds=pd.DataFrame(report['autoencoder_runs']); seeds['Flag rate (%)']=100*seeds.holdout_flag_rate; plot(px.bar(seeds,x='seed',y='Flag rate (%)',text='holdout_flagged',title='Holdout flag rates across five training seeds')); st.caption('Random initialization influences the selected observations. These rates are not confidence intervals or accuracy estimates.')
    st.markdown('#### Live model response surfaces'); st.caption('The grid evaluates hypothetical magnitude and depth pairs using empirical reference percentiles. Default bounds are magnitude 3–7 and depth 0–40 km.')
    resolution=st.slider('Grid resolution',10,50,30,key='cmp_res'); model=st.radio('Surface model',['Isolation Forest','Autoencoder'],horizontal=True,key='cmp_surface_model')
    payload = SurfaceRequest(resolution=resolution).model_dump()
    try:
        models = current_models()
    except Exception:
        st.session_state.pop('cmp_grid', None)
        st.info('Response surface unavailable. Check comparative API.')
        download(h,'holdout_comparison')
        return
    signature = live_signature('cmp_grid', payload, models)
    if st.button('Generate response surface',key='cmp_surface'):
        st.session_state.pop('cmp_grid', None)
        try:
            result = validate_surface(request('/predict/surface', payload), payload, models)
            st.session_state['cmp_grid'] = (signature, {**result, 'api_endpoint': surface_endpoint()})
        except Exception:
            st.error('Response surface unavailable. Check comparative API.')
    saved = st.session_state.get('cmp_grid')
    if saved:
        r = saved[1]
        for warning in r['scope_warnings']: st.warning(warning)
        k = 'isolation_forest' if model == 'Isolation Forest' else 'autoencoder'
        z = np.asarray(r[k]['percentiles']).reshape(r['shape'])
        fig = go.Figure(go.Surface(x=r['magnitude'], y=r['depth_km'], z=z, cmin=0, cmax=100,
                                   colorscale='Viridis', colorbar=dict(title='Percentile')))
        fig.update_layout(height=480, scene=dict(xaxis_title='Magnitude', yaxis_title='Depth (km)',
                          zaxis_title='Reference percentile', zaxis=dict(range=[0,100])))
        plot(fig)
        st.caption(f"Saved API response generated at {r['generated_at_utc']}. Surface interpolation is graphical only.")
        st.download_button('Download grid (JSON)', json.dumps(r), file_name='response_surface.json',
                           mime='application/json')
    download(h,'holdout_comparison')

def evidence(d,report,meta):
    st.subheader('Scientific evidence and limitations')
    nlg.model_events(d,'fixed research reference','2018–2024; California-area bounding rectangle; M≥3; separate temporal holdout.')
    st.markdown('**Population:** USGS catalog, magnitude ≥3, 2018–2024, latitude 32–42.2°, longitude −125–−114°. Bounding box, not California state boundaries. Two events were removed based on later USGS event-type verification; original measurements were retained.')
    st.markdown('**Evaluation:** Isolation Forest fit 2018–2022. PCA and autoencoder fit 2018–2021; 2022 internal validation for neural early stopping. All thresholds use development scores, not the 2023–2024 holdout. Fitting protocols differ.')
    st.markdown('**Uncertainty:** No verified anomaly labels; no accuracy, forecast skill or risk probability established. Missing depth uncertainty is unknown, not zero. Negative depths are clipped only for model input. Two features cannot capture all seismic processes.')
    st.markdown('[USGS catalog documentation](https://earthquake.usgs.gov/fdsnws/event/1/)')
    with st.expander('Training and evaluation metadata'): st.json(report)
    with st.expander('Isolation Forest diagnostics metadata'): st.json(meta)
    st.caption('Source SHA-256: '+SHA); download(d,'full_catalog_scores')

def render_section():
    st.markdown("""<div style="background:radial-gradient(ellipse at 85% 10%,#164353 0%,transparent 60%),linear-gradient(120deg,#101f30,#0b1423);border:1px solid #29455a;border-radius:16px;padding:28px;margin-bottom:12px"><div style="color:#34e3c0;letter-spacing:.15em;font-size:12px">HAZARDSCOPE USA / RESEARCH OBSERVATORY</div><h2 style="color:#e9f1ff;margin:12px 0">Seismic ML Intelligence</h2><p style="color:#c5d5e8">Explore how three unsupervised methods interpret the same recorded earthquake measurements.</p></div>""",unsafe_allow_html=True)
    st.info('Fixed research reference: California-area bounding box, 2018–2024, magnitude ≥ 3. Global sidebar region, recent time window and minimum magnitude controls do not change this workspace.')
    st.warning(CAUTION)
    section=st.radio('Research workspace',['Overview','Event analyzer','Spatial intelligence','Neural laboratory','Model reliability','Scientific evidence','Legacy explorer'],horizontal=True,key='cmp_section')
    if section=='Legacy explorer':
        from src.ml_intelligence import render_section as legacy
        legacy(); return
    paths=[SOURCE,AE/'evaluation_report.json',AE/'reconstruction_scores.csv',AE/'training_history.csv',IF/'diagnostics.csv',IF/'diagnostics.metadata.json']
    try: d,history,report,meta=load_data(tuple((p.stat().st_mtime_ns,p.stat().st_size) for p in paths))
    except Exception: st.error('Historical comparison blocked. Check the local catalog, model reports and diagnostics for this release.'); return
    h=d[d.split=='holdout']; st.caption('Historical snapshot checks passed. Live inference is separate from precomputed diagnostics.')
    if section=='Overview': overview(d,h)
    elif section=='Event analyzer': analyzer(d)
    elif section=='Spatial intelligence': spatial(d,h)
    elif section=='Neural laboratory': laboratory(d,history,report)
    elif section=='Model reliability': reliability(h,report)
    else: evidence(d,report,meta)


def activation_lab(d):
    st.subheader('Inside the trained autoencoder')
    st.write('Inspect a real forward pass through seed 42. Connections show signed learned weights; node labels show actual standardized activations. This is not a simulation of seismic wave propagation.')
    source=st.radio('Activation input',['Hypothetical measurements','Historical catalog event'],horizontal=True,key='act_source')
    if source=='Historical catalog event':
        eid=st.selectbox('Catalog event',d.id.tolist(),key='act_event'); row=d[d.id==eid].iloc[0]; mag=float(row.magnitude); depth=float(row.depth_km)
    else:
        eid=None; c1,c2=st.columns(2); mag=c1.number_input('Magnitude',-2.,10.,5.35,key='act_mag'); depth=c2.number_input('Depth (km)',-20.,750.,30.63,key='act_depth')
    payload=dict(magnitude=mag,depth_km=depth,reference_region='california_bbox',event_id=eid)
    try:
        models=current_models()
    except Exception:
        st.session_state.pop('act_result',None); st.info('Activation API unavailable. Historical charts remain usable.'); return
    sig=live_signature('act_result', payload, models)
    if st.button('Trace trained network',key='act_run'):
        st.session_state.pop('act_result',None)
        try:
            result = validate_activation(request('/predict/activations', payload), payload, models)
            st.session_state['act_result'] = (sig, result)
        except Exception: st.error('Activation request failed. Check comparative server.')
    saved=st.session_state.get('act_result')
    if not saved or saved[0]!=sig: return
    r=saved[1]
    for warning in r.get('scope_warnings', []): st.warning(warning)
    layers=r['layers']; names=['Standardized input','Encoder (tanh)','Latent (linear)','Decoder (tanh)','Output (linear)']; coords=[[(i,j-(len(v)-1)/2) for j in range(len(v))] for i,v in enumerate(layers)]
    maxw=max(abs(w) for mat in r['weights'] for row in mat for w in row) or 1
    def frame(stage):
        f=go.Figure()
        for i,mat in enumerate(r['weights']):
            for j,row in enumerate(mat):
                for k,w in enumerate(row):
                    x,y=coords[i][k]; u,v=coords[i+1][j]
                    f.add_trace(go.Scatter(x=[x,u],y=[y,v],mode='lines',line=dict(color='#60a5fa' if w>=0 else '#e9bc72',dash='solid' if w>=0 else 'dash',width=.5+3*abs(w)/maxw),opacity=.8 if i<stage else .12,hoverinfo='text',text=f'Weight: {w:.5f}',showlegend=False))
        for i,pts in enumerate(coords):
            f.add_trace(go.Scatter(x=[x for x,y in pts],y=[y for x,y in pts],mode='markers+text',text=[f'{v:.2f}' if i<=stage else '' for v in layers[i]],textposition='top center',marker=dict(size=15,color='#34e3c0' if i<=stage else '#536478'),showlegend=False,hoverinfo='text'))
        return f
    stage=st.slider('Forward-pass stage',0,4,4,key='act_stage'); speed=st.select_slider('Playback speed (layers/sec)',[1,2,4],value=2,key='act_speed')
    nlg.activation(r,stage,speed)
    f=frame(stage); f.frames=[go.Frame(name=str(i),data=frame(i).data) for i in range(5)]
    f.update_layout(height=530,xaxis=dict(tickvals=list(range(5)),ticktext=names,range=[-.45,4.45]),yaxis=dict(visible=False,range=[-4.5,4.5]),updatemenus=[dict(type='buttons',x=0,y=1.12,buttons=[dict(label='Play',method='animate',args=[None,dict(frame=dict(duration=1000//speed,redraw=True),transition=dict(duration=0),fromcurrent=False)]),dict(label='Pause',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0),transition=dict(duration=0))])])])
    plot(f); st.caption('Solid blue = nonnegative weight; dashed amber = negative weight. Width scales with absolute weight. Revealed node values are actual activations. Playback reveals one fixed forward pass, not training.')
    st.dataframe(pd.DataFrame([{'Layer':names[i],'Node':j+1,'Activation':v} for i,vs in enumerate(layers) for j,v in enumerate(vs)]),hide_index=True,width='stretch')
    st.metric('Reconstruction MSE',f"{r['score']:.6f}"); st.caption(CAUTION)
    st.download_button('Download activation trace',json.dumps(r,indent=2),file_name='activation_trace.json',mime='application/json')
