"""Read-only end-to-end artifact verification. python -m chainmetry.verify"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from . import config as C, service, bts_model
from .finalize import FINAL, MODEL, sha, metrics, verify_bts, split_cohorts

def run():
    report=json.loads((FINAL/'metrics.json').read_text())
    if sha(C.MODEL_READY_FILE)!=report['source_sha256']:raise ValueError('Source dataset changed')
    source=pd.read_csv(C.MODEL_READY_FILE,parse_dates=['order_date','actual_delivery_date'])
    parts,_=split_cohorts(source)
    test=pd.read_csv(FINAL/'test_predictions.csv')
    if test.shipment_id.tolist()!=parts['test'].shipment_id.tolist():raise ValueError('Final test cohort changed')
    model=service.get_model();p=model.proba(test)
    if not np.allclose(p,test.risk_probability,atol=1e-12,rtol=0):raise ValueError('Model/prediction mismatch')
    actual=metrics(test.late_delivery,p,model.threshold)
    for key in ['roc_auc','average_precision','brier','expected_cost']:
        if not np.isclose(actual[key],report['results']['operations'][key],atol=1e-9):raise ValueError(f'Aggregate mismatch: {key}')
    bts=verify_bts();hist=pd.read_csv(C.PROCESSED/'bts_experiment/test.csv')
    saved=pd.read_csv(C.REPORTS/'chainmetry3/bts_experiment/test_predictions.csv')
    delta=float(np.max(abs(bts_model.predict(hist)-saved['CatBoost_BTS-enhanced_probability'])))
    if delta>1e-12:raise ValueError('Portable BTS model mismatch')
    from fastapi.testclient import TestClient
    from api.main import app
    client=TestClient(app)
    rows=json.loads(test.head(3).to_json(orient='records'))
    assert client.get('/health').status_code==200
    score=client.post('/score',json={'shipments':rows});assert score.status_code==200,score.text
    rec=client.post('/recommend',json={'shipments':rows});assert rec.status_code==200,rec.text
    manifest=FINAL/'input_manifest.json'
    original_count=0
    if manifest.exists():
        original=json.loads(manifest.read_text())
        for relative,digest in original.items():
            if sha(C.ROOT/relative)!=digest:raise ValueError(f'Original artifact changed: {relative}')
        original_count=len(original)
    weather=FINAL/'weather.json'
    snapshot=json.loads(weather.read_text()) if weather.exists() else None
    result={'status':'PASS','original_artifacts_verified':original_count,'source_rows':len(source),'test_rows':len(test),
        'serving_roc_auc':actual['roc_auc'],'bts_original_prediction_max_delta':delta,
        'api_health_score_recommend':'PASS','saved_weather_mode':snapshot['mode'] if snapshot else None,
        'weather_fetched_at':snapshot['fetched_at'] if snapshot else None,
        'weather_note':'Saved snapshot only; run live refresh separately to validate current connectivity.'}
    print(json.dumps(result,indent=2));return result

if __name__=='__main__':run()
