"""FastAPI uses the same operations bundle and validation as Streamlit."""
import json
import os
import secrets
import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chainmetry import config as C, features as F, service
app=FastAPI(title='Chainmetry capstone API',version='3.1',description='Synthetic-outcome research prototype')

class Shipments(BaseModel):
    shipments:list[dict]=Field(...,min_length=1,max_length=500)

def call(fn,*args):
    try:return fn(*args)
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc
    except (FileNotFoundError,ImportError,AttributeError) as exc:raise HTTPException(503,'Model unavailable; run the final build under the pinned environment') from exc

@app.get('/health')
def health():
    m=call(service.get_model)
    return {'status':'ok','profile':m.meta['profile'],'synthetic_outcomes':True,'threshold':m.threshold,
            'n_features':len(m.columns),'required_fields':m.num_cols+F.CAT,'weather_changes_score':False}

@app.post('/score')
def score(req:Shipments):return call(service.score,req.shipments)

@app.post('/recommend')
def recommend(req:Shipments):return call(service.recommend,req.shipments)

@app.get('/live/summary')
def live_summary():
    f=C.REPORTS/'final/weather.json'
    if not f.exists():raise HTTPException(404,'No weather context snapshot available')
    return json.loads(f.read_text())

@app.post('/live/refresh')
def refresh(x_refresh_token:str|None=Header(default=None)):
    key=os.environ.get('CHAINMETRY_REFRESH_TOKEN')
    if not key or not secrets.compare_digest(x_refresh_token or '',key):raise HTTPException(403,'Configured refresh token required')
    from chainmetry.weather_context import refresh
    try:return refresh()
    except Exception as exc:raise HTTPException(502,'NWS refresh failed; previous snapshot retained') from exc
