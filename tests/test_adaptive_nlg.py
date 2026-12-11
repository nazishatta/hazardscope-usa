import pandas as pd
import numpy as np
from src import adaptive_nlg as n

def test_finite_values():
    assert n.finite_series(pd.DataFrame({'x':[1,'2',np.inf,None,'bad']}),'x').tolist()==[1.,2.]

def test_empty_and_missing():
    assert 'no valid' in n.describe(pd.DataFrame(),'x','X')
    assert n.finite_series(None,'x').empty

def test_describe_denominator():
    s=n.describe(pd.DataFrame({'x':[2,4,None]}),'x','Speed','km/h')
    assert '2 valid values of 3' in s and '3.00 km/h' in s

def test_terms_empty():
    t,count=n.ranked_terms(['',None,'the and']); assert t.empty and count==1

def test_terms_deterministic():
    docs=['winter storm warning','winter storm snow','wind advisory']
    a,count=n.ranked_terms(docs); b,_=n.ranked_terms(docs)
    assert count==3 and len(a)>0 and a.equals(b)
    assert (a['Mean TF-IDF']>=0).all()

def test_stale_quakes(monkeypatch):
    seen=[]; monkeypatch.setattr(n,'panel',lambda *a:seen.append(a))
    n.quakes(None,'VA',7,3,100,True); assert 'hidden' in seen[0][0] and 'VA' in seen[0][1]

def test_history_cap(monkeypatch):
    seen=[]; monkeypatch.setattr(n,'panel',lambda *a:seen.append(a))
    n.history([{'year':2020}], 'floods','VA','sample',3); assert '2 additional' in seen[0][0] and 'station records' in seen[0][0]

def test_dbscan_delta(monkeypatch):
    seen=[]; monkeypatch.setattr(n,'panel',lambda *a:seen.append(a))
    n.dbscan(dict(clusters=1,noise=2,total=4),dict(clusters=1,noise=0,total=4),75,150,3,False)
    assert '50.0%' in seen[0][0] and '-2' in seen[0][0]

def test_cross_missing_not_zero(monkeypatch):
    seen=[]; monkeypatch.setattr(n,'panel',lambda *a:seen.append(a))
    n.cross(pd.DataFrame([{'Source':'USGS','Count':None,'Status':'Stale','Time horizon':'7 days'}]),'VA'); assert 'unavailable' in seen[0][0]

def test_model_counts(monkeypatch):
    seen=[]; monkeypatch.setattr(n,'panel',lambda *a:seen.append(a))
    n.model_events(pd.DataFrame({'votes':[0,1,3]}),'holdout','filter'); assert '2 flagged by at least one' in seen[0][0] and '1 flagged by all three' in seen[0][0]
