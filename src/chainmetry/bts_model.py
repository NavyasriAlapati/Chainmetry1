"""Portable original BTS challenger; historical experiment use only.
Native CatBoost plus explicit one-hot schema avoids unpickling an old sklearn pipeline.
"""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from . import config as C

@lru_cache(maxsize=1)
def artifacts():
    folder=C.MODELS/'final'
    schema=json.loads((folder/'bts_schema.json').read_text())
    m=CatBoostClassifier();m.load_model(str(folder/'bts_challenger.cbm'))
    return m,schema

def matrix(df):
    _,s=artifacts()
    pieces=[df[s['numeric']].to_numpy(dtype=float)]
    for c,values in zip(s['categorical'],s['categories']):
        pieces.append(np.column_stack([df[c].eq(value).to_numpy(dtype=float) for value in values]))
    return np.hstack(pieces)

def predict(df):
    m,_=artifacts();return m.predict_proba(matrix(df))[:,1]

def explanations(df,k=3):
    from catboost import Pool
    m,s=artifacts();X=matrix(df)
    shap=m.get_feature_importance(Pool(X),type='ShapValues')[:,:-1]
    names=list(s['numeric'])+s['categorical'];out=[]
    merged=shap[:,:len(s['numeric'])]
    offset=len(s['numeric']);parts=[merged]
    for values in s['categories']:
        parts.append(shap[:,offset:offset+len(values)].sum(axis=1,keepdims=True));offset+=len(values)
    impacts=np.hstack(parts)
    for row in impacts:
        top=np.argsort(row)[::-1];top=[i for i in top if row[i]>0][:k]
        out.append([{'feature':names[i],'raw_log_odds_SHAP':float(row[i])} for i in top])
    return out
