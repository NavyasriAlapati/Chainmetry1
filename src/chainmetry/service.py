"""Shared inference/validation for dashboard and API."""
import json
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from . import config as C, features as F
from .model import ChainmetryModel
from . import prescribe

EXTRA=['shipment_id','receiver_id','receiver_budget_usd','shipping_cost_usd',
       'alternate_route_available','alternate_route_cost_usd','alternate_route_transit_days']

@lru_cache(maxsize=1)
def get_model():
    path=Path(os.environ.get('CHAINMETRY_MODEL_PATH',str(C.MODELS/'final/operations.joblib')))
    return ChainmetryModel.load(path)

def validate(rows, recommendations=False):
    if not isinstance(rows,list) or not 1<=len(rows)<=500:raise ValueError('Supply 1 to 500 shipment objects')
    m=get_model();required=m.num_cols+F.CAT+(EXTRA if recommendations else [])
    for i,row in enumerate(rows):
        if not isinstance(row,dict):raise ValueError(f'Row {i}: object required')
        missing=[c for c in required if c not in row]
        if missing:raise ValueError(f'Row {i}: missing {missing}')
    df=pd.DataFrame(rows)
    for identifier in ['shipment_id'] + (['receiver_id'] if recommendations else []):
        if identifier in df and not df[identifier].map(lambda v:isinstance(v,(str,int)) and not isinstance(v,bool) and bool(str(v).strip()) and len(str(v))<=256).all():
            raise ValueError(f'{identifier}: nonempty string or integer required')
    if 'shipment_id' in df and not df.shipment_id.is_unique:raise ValueError('Shipment IDs must be unique')
    for c in F.CAT:
        allowed={x[len(c)+1:] for x in m.columns if x.startswith(c+'_')}
        if not df[c].map(lambda v:isinstance(v,str) and v in allowed).all():raise ValueError(f'Unknown or missing {c}')
    numeric=list(m.num_cols)+(EXTRA[2:] if recommendations else [])
    for c in dict.fromkeys(numeric):
        original=df[c];converted=pd.to_numeric(original,errors='coerce')
        invalid=~np.isfinite(converted)
        if c in {'supplier_late_rate_90d','lane_late_rate_90d'}:invalid &= original.notna()
        if invalid.any():raise ValueError(f'{c}: finite numeric input required (null allowed only for history)')
        df[c]=converted
    for c in ['supplier_late_rate_90d','lane_late_rate_90d']:
        if c in df and not df[c].dropna().between(0,1).all():raise ValueError(f'{c}: values must be between 0 and 1')
    for c in ['scheduled_transit_days','quantity','weight_kg','route_distance_km']:
        if c in df and (df[c]<=0).any():raise ValueError(f'{c}: positive values required')
    for c in [c for c in numeric if c.endswith('_flag')]:
        if not df[c].isin([0,1]).all():raise ValueError(f'{c}: must be 0 or 1')
    if recommendations:
        if df.receiver_id.isna().any():raise ValueError('receiver_id required')
        if not df.alternate_route_available.isin([0,1]).all():raise ValueError('alternate_route_available: must be 0 or 1')
        if (df[['receiver_budget_usd','shipping_cost_usd']]<0).any().any():raise ValueError('Budgets and shipping costs cannot be negative')
        active=df.alternate_route_available.eq(1)
        if (df.loc[active,'alternate_route_cost_usd']<0).any() or (df.loc[active,'alternate_route_transit_days']<=0).any():raise ValueError('Active alternatives require nonnegative cost and positive transit days')
    return df.reset_index(drop=True)

def score(rows):
    m=get_model();df=validate(rows);p=m.proba(df);reasons=m.reasons(df)
    return [dict(shipment_id=str(df.shipment_id.iloc[i]) if 'shipment_id' in df else str(i),
        risk_probability=float(v),risk_band=str(m.band(p)[i]),alert=bool(v>=m.threshold),
        reasons=reasons[i],profile=m.meta['profile']) for i,v in enumerate(p)]

def recommend(rows):
    plan=prescribe.recommend(get_model(),validate(rows,True))
    return {'summary':prescribe.summary(plan),'actions':json.loads(plan.to_json(orient='records')),
       'interpretation':'Associational model scenarios; human review required. No bookings or live carrier quotes.'}
