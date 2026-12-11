"""Deterministic, source-aware natural-language generation (no external AI API)."""
import math
import re
import numpy as np
import pandas as pd


def finite_series(frame, column):
    if frame is None or column not in frame:
        return pd.Series(dtype=float)
    s = pd.to_numeric(frame[column], errors='coerce')
    return s[np.isfinite(s)].astype(float)


def describe(frame, column, label, unit=''):
    s = finite_series(frame, column)
    if s.empty:
        return f'{label}: no valid numeric measurements available.'
    suffix = ' '+unit if unit else ''
    return (f'{label}: {len(s):,} valid values of {len(frame):,} rows; median '
            f'{s.median():.2f}{suffix}, range {s.min():.2f}–{s.max():.2f}{suffix}.')


def panel(findings, settings, limits, meaning='The displayed values describe the selected population, not a prediction.'):
    import streamlit as st
    with st.container(border=True):
        st.markdown('**Adaptive Scientific Interpretation · NLG**')
        for label, value in [('What the data shows',findings),('How to interpret it',meaning),('Effect of your settings',settings),('Scientific limitations',limits)]:
            # Escape Markdown metacharacters in externally supplied text; never render raw HTML.
            safe = re.sub(r'([\\`*_{}\[\]()<>#+!|~$])',r'\\\1',str(value))
            st.markdown('**'+label+'** — '+safe,unsafe_allow_html=False)
        st.caption('Deterministic natural-language generation from the displayed data and settings; no generative AI service or additional source request.')


def history(events, category, region, coverage, total):
    units={'hurricanes':'storm records','tsunamis':'tsunami-source records','wildfires':'perimeter-derived incident records','floods':'station records','fema':'declaration records'}
    name=units.get(category,'source records')
    years=finite_series(pd.DataFrame(events),'year')
    facts=f'{len(events):,} {name} are displayed in {region}.'
    if not years.empty: facts+=f' Recorded years span {int(years.min())}–{int(years.max())}.'
    if total>len(events): facts+=f' {total-len(events):,} additional retrieved records are omitted by the display cap.'
    panel(facts, f'Category: {category}; region: {region}; source coverage: {coverage}.', 'Source-specific sampling and geography apply. These counts are not a count of impacts, casualties, or physical risk. Playback is not a new observation.')


def quakes(frame, region, days, mag, depth, stale=False, truncated=False):
    settings=f'Region {region}; past {days} days; minimum magnitude {mag:.1f}; maximum depth {depth} km.'
    if frame is None:
        panel('No matching fetched earthquake data are available.' if not stale else 'Earlier earthquake results are hidden because the query settings changed.', settings, 'Fetch matching USGS observations before interpreting counts. Missing data are not zero events.')
        return
    facts=f'{len(frame):,} fetched records. '+describe(frame,'magnitude','Reported magnitude')+' '+describe(frame,'depth_km','Reported depth','km')
    panel(facts,settings,'USGS uses an approximate bounding rectangle; records are not risk estimates.'+(' Query reached its cap; coverage may be incomplete.' if truncated else ''))


def wind(frame, region, rows, cols, paths, surface=None):
    settings=f'Region {region}; requested grid {rows} × {cols}; requested paths {paths}.'
    if surface: settings+=f' Selected scalar field: {surface}.'
    if frame is None:
        panel('No wind grid matching these settings is available.',settings,'Fetch the current grid. Missing data are not calm wind.'); return
    panel(f'{len(frame):,} returned grid rows. '+describe(frame,'speed','Sampled 10 m wind','km/h')+' '+describe(frame,'pressure','Sampled sea-level pressure','hPa'),settings,'Model samples, not station measurements or gust warnings. Requested paths may differ from rendered paths. Animation speed does not change meteorological time.')


def ranked_terms(texts, limit=12):
    """Mean per-document normalized TF-IDF, not a severity or probability score."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    documents=[re.sub(r'\s+',' ',str(x)).strip()[:12000] for x in texts if isinstance(x,str) and x.strip()]
    if not documents: return pd.DataFrame(columns=['Term','Mean TF-IDF']),0
    try:
        vectorizer=TfidfVectorizer(stop_words='english',ngram_range=(1,2),max_features=3000,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z-]{2,}\b',sublinear_tf=True)
        matrix=vectorizer.fit_transform(documents)
    except ValueError:
        return pd.DataFrame(columns=['Term','Mean TF-IDF']),len(documents)
    values=np.asarray(matrix.mean(axis=0)).ravel()
    table=pd.DataFrame({'Term':vectorizer.get_feature_names_out(),'Mean TF-IDF':values}).sort_values(['Mean TF-IDF','Term'],ascending=[False,True]).head(limit)
    return table,len(documents)


def alerts(filtered, category, severity, urgency, fetched):
    facts=f'{len(filtered):,} alert records match the filters.'
    if len(filtered) and 'has_polygon' in filtered: facts+=f' {int(filtered.has_polygon.sum()):,} have an official alert polygon.'
    if len(filtered) and 'event' in filtered:
        counts=filtered.event.fillna('Not supplied').astype(str).value_counts()
        leaders=counts[counts==counts.max()].index.tolist()
        facts+=' Most frequent alert '+('type: ' if len(leaders)==1 else 'types (tie): ')+', '.join(leaders[:4])+f' ({int(counts.max())} each).'
        if len(leaders)>4: facts+=' Additional tied types exist.'
    panel(facts,f'Type {category}; severity {severity}; urgency {urgency}; fetched {fetched}.','Alert records may expire after fetch; no absence-of-risk claim. Official descriptions and safety instructions remain authoritative.')
    if 'description' in filtered and not filtered.empty:
        import streamlit as st
        with st.expander('NLP · Terms in the filtered official descriptions'):
            table,n=ranked_terms(filtered.description.tolist())
            st.caption(f'{n:,} nonempty description documents; TF-IDF unigram/bigram features; mean across documents. Descriptions limited to 12,000 characters; stop words removed. Terms describe wording, not hazard severity or recommended action.')
            if table.empty: st.info('No usable terms in the selected descriptions.')
            else:
                st.dataframe(table,hide_index=True,width='stretch')
                st.bar_chart(table.set_index('Term')['Mean TF-IDF'],horizontal=True)


def dbscan(a,b,eps,other,minimum,truncated):
    def line(x):
        return f"{x['clusters']} clusters, {x['noise']}/{x['total']} noise points ({100*x['noise']/x['total']:.1f}%)" if x['total'] else 'no valid locations'
    delta=b['noise']-a['noise']
    panel(f'Run A: {line(a)}. Run B: {line(b)}. Noise count changes by {delta:+d}.',f'Haversine radius changes from {eps} to {other} km with min_samples fixed at {minimum}.','Cluster labels are arbitrary; matching counts do not prove matching membership. Clusters do not identify faults or hazard zones.'+(' Query capped.' if truncated else ''),'A larger neighborhood changes density connectivity on the same recorded locations.')


def cross(summary, region):
    parts=[]
    for row in summary.to_dict('records'):
        val=row['Count']; count=f'{int(val):,}' if pd.notna(val) else 'unavailable'
        parts.append(f"{row['Source']}: {count} ({row['Status']}; {row['Time horizon']})")
    panel('; '.join(parts)+'.',f'Selected region: {region}. Each source has its own query and freshness status.','Counts have different definitions and denominators; do not sum, rank or compare them as hazard risk.')


def forecast(hour, metric, label, days):
    panel(describe(hour,metric,label),f'Selected hourly forecast metric: {label}; requested horizon {days} days.','Point-model estimates, not observations or a state average. The summary covers the full returned series, not the browser playback frame.')


def methods(statuses, region):
    panel('; '.join(f'{name.upper()}: {status}' for name,status in statuses.items())+'.',f'Selected region: {region}. Query matching checked for USGS, NWS, FEMA and point weather.','Snapshot status does not establish external source completeness. Wind grid matching is evaluated in its own workspace. Historical ML uses a separate fixed reference.')


def model_events(frame, context, settings):
    facts=f'{len(frame):,} records in {context}. '+describe(frame,'magnitude','Magnitude')+' '+describe(frame,'depth_km','Depth','km')
    if 'votes' in frame and len(frame): facts+=f' {int(frame.votes.gt(0).sum())} flagged by at least one model; {int(frame.votes.eq(3).sum())} flagged by all three.'
    panel(facts,settings,'Novelty is relative to a fixed historical reference. Not forecast skill, risk or accuracy; geographic and feature-space coordinates have different meanings.')


def comparison(i,a,mag,depth):
    def describe_model(v):
        return f"{'Flagged' if v['classification']=='unusual_in_reference' else 'Not flagged'}; empirical percentile {v['reference_score_percentile']:.2f}; score {v['anomaly_score']:.5f}, cutoff {v['threshold']:.5f}"
    agreement=i['classification']==a['classification']
    panel('Isolation Forest: '+describe_model(i)+'. Autoencoder: '+describe_model(a)+'. The two classifications '+('agree.' if agreement else 'differ.'),f'Magnitude {mag:.2f}; reported depth {depth:.2f} km; verified response for current input.', 'Raw model scores are not on a common scale; empirical percentiles are not probabilities of danger. Below-reference magnitudes and clipped negative depths require caution.')


def training(hist, seed, epoch, best, speed):
    shown=hist[hist.epoch<=epoch].sort_values('epoch')
    if shown.empty: return
    last=shown.iloc[-1]
    panel(f"Seed {seed}, displayed through epoch {int(last.epoch)}: fit MSE {last.fit_loss:.6f}; validation MSE {last.validation_loss:.6f}. Best validation epoch in the full saved run: {best['best_epoch']}.",f'Epoch reveal {epoch}; animation speed {speed} epochs/sec.','Recorded training, not live retraining. Best epoch uses internal validation; seed 42 remains the prespecified inference model. Reaching the epoch limit does not prove convergence.')


def activation(r,stage,speed):
    layers=r['layers']; v=np.asarray(layers[stage],dtype=float)
    panel(f'Layer {stage+1} of {len(layers)} contains {len(v)} activation values, from {v.min():.4f} to {v.max():.4f}. Full forward-pass reconstruction MSE: {r["score"]:.6f}.',f'Stage slider {stage}; playback {speed} layers/sec.','Activations are computed for the selected input; node values have no direct physical seismic meaning. Playback reveals a fixed pass.')


def sensitivity(h, score_col, model, cutoff):
    s=finite_series(h,score_col)
    n=int(s.ge(cutoff).sum())
    panel(f'{n}/{len(s)} valid holdout scores meet or exceed the fixed cutoff {cutoff:.6f}.' if len(s) else 'No valid holdout scores.',f'Model {model}; development-defined cutoff is unchanged.','The plotted alternative cutoffs are exploratory; holdout data must not calibrate a replacement threshold. Flagging rates are not accuracy.')
