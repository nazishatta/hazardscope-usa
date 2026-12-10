"""Historical seismic chronology and linked feature-space exploration."""
from src import adaptive_nlg as nlg
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import altair as alt
import streamlit as st

COLORS=['#6487aa','#60a5fa','#e9bc72','#34e3c0']
SYMBOLS=['circle','square','diamond','cross']

def monthly_counts(q):
    dates=pd.to_datetime(q.time,utc=True).dt.tz_localize(None).dt.to_period('M')
    months=pd.period_range(dates.min(),dates.max(),freq='M')
    counts=dates.value_counts().reindex(months,fill_value=0).sort_index()
    return dates,counts

def chronology_figure(q,speed):
    dates,counts=monthly_counts(q)
    months=counts.index
    def traces(month):
        subset=q.loc[dates<=month]
        result=[]
        for v in range(4):
            a=subset[subset.votes==v]
            result.append(go.Scattergeo(lon=a.lon.tolist(),lat=a.lat.tolist(),mode='markers',name=f'{v} models flagging',marker=dict(color=COLORS[v],symbol=SYMBOLS[v],size=4+2*v,opacity=.8),text=[f'{i} · M{m:.2f} · {t.isoformat()}' for i,m,t in zip(a.id,a.magnitude,a.time)],hovertemplate='%{text}<extra></extra>'))
        return result
    f=go.Figure(data=traces(months[0]))
    f.frames=[go.Frame(name=str(m),data=traces(m),traces=[0,1,2,3],layout=go.Layout(title_text=f'Through {m} UTC · {int(counts.loc[:m].sum()):,} records')) for m in months]
    f.update_geos(projection_type='mercator',lonaxis_range=[-126,-113],lataxis_range=[31,43],showland=True,landcolor='#172b40',showocean=True,oceancolor='#0b1423',showcountries=True,countrycolor='#65798f',showsubunits=True,subunitcolor='#53677b',bgcolor='#101828')
    f.update_layout(height=580,template='plotly_dark',paper_bgcolor='#101828',title=f'Through {months[0]} UTC · {int(counts.iloc[0]):,} records',margin=dict(t=105,b=100,l=12,r=12),legend=dict(orientation='h',y=-.16),updatemenus=[dict(type='buttons',x=0,y=1.12,buttons=[dict(label='Play',method='animate',args=[None,dict(fromcurrent=True,frame=dict(duration=int(1000/speed),redraw=True),transition=dict(duration=0))]),dict(label='Pause',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))])])],sliders=[dict(currentvalue=dict(prefix='UTC month: '),steps=[dict(label=str(m),method='animate',args=[[str(m)],dict(mode='immediate',frame=dict(duration=0,redraw=True),transition=dict(duration=0))]) for m in months])])
    return f

def render(q):
    st.divider(); st.subheader('Historical seismic chronology')
    st.write('Replay the filtered historical catalog in recorded UTC month order. Each frame accumulates all selected records through that month, including months with no new records. This is not a forecast or a simulation of earthquake propagation.')
    dates,counts=monthly_counts(q)
    table=pd.DataFrame({'UTC month':counts.index.astype(str),'New records':counts.values,'Cumulative records':counts.cumsum().values})
    st.plotly_chart(go.Figure(go.Bar(x=table['UTC month'],y=table['New records'],marker_color='#60a5fa')).update_layout(template='plotly_dark',height=290,title='Recorded events per UTC month',yaxis_title='Events',xaxis_title='UTC month'),width='stretch',key='geo_month_counts')
    speed=st.select_slider('Chronology playback (months per second)',options=[1,2,4,8],value=2,key='geo_chrono_speed')
    nlg.panel(f'{len(q):,} filtered records across {len(counts)} calendar months; busiest month has {int(counts.max())} records.',f'Playback {speed} months/sec; parent spatial filters apply.','Summary describes the full filtered period, not the current client-side playback frame or Altair brush.')
    if st.checkbox('Load historical map animation',key='geo_chrono_enable'):
        st.plotly_chart(chronology_figure(q,speed),width='stretch',key='geo_chrono_map')
    st.caption('Marker color, shape and size encode the number of models flagging each record, not magnitude or hazard. Map context requires Plotly geographic assets; the table remains available without them.')
    with st.expander('Monthly counts and download'):
        st.dataframe(table,hide_index=True,width='stretch'); st.download_button('Download monthly counts',table.to_csv(index=False),file_name='historical_monthly_counts.csv',key='geo_chrono_csv')
    st.subheader('Linked magnitude–depth exploration')
    st.write('Drag a rectangle in the scatterplot to filter the depth histogram. Clear the selection to restore all filtered records. Both views use the same historical population.')
    a=q[['id','magnitude','depth_km','votes']].copy(); a['Model count']=a.votes.astype(str)
    brush=alt.selection_interval(name='feature_brush')
    base=alt.Chart(a)
    scatter=base.mark_point(filled=True,size=52).encode(x=alt.X('magnitude:Q',title='Reported magnitude',scale=alt.Scale(zero=False)),y=alt.Y('depth_km:Q',title='Reported depth (km)'),color=alt.condition(brush,alt.Color('Model count:N',scale=alt.Scale(domain=['0','1','2','3'],range=COLORS)),alt.value('#48576b')),shape=alt.Shape('Model count:N',scale=alt.Scale(domain=['0','1','2','3'],range=['circle','square','diamond','cross'])),tooltip=['id:N','magnitude:Q','depth_km:Q','Model count:N']).add_params(brush).properties(height=320)
    hist=base.transform_filter(brush).mark_bar(color='#34e3c0').encode(x=alt.X('depth_km:Q',bin=alt.Bin(maxbins=24),title='Reported depth (km)'),y=alt.Y('count():Q',title='Selected records')).properties(height=190)
    st.altair_chart(alt.vconcat(scatter,hist).resolve_scale(x='independent'),width='stretch')
    st.caption('Linked brushing changes the histogram only; the earlier WebGL map and event table retain their explicit sidebar-independent filters.')
