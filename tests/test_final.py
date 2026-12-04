import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from chainmetry import config as C, service, drift, weather_context
from chainmetry.finalize import FINAL, MODEL, COHORTS, split_cohorts, lock_threshold, verify_bts


def original():return pd.read_csv(C.MODEL_READY_FILE,parse_dates=['order_date','actual_delivery_date'])


def test_cohorts_mature_without_selective_dropping():
    d=original();parts,info=split_cohorts(d)
    seen=set()
    for name,p in parts.items():
        assert not seen.intersection(p.shipment_id)
        seen.update(p.shipment_id)
        cutoff=info[name]['outcomes_available_before']
        if cutoff:assert (p.actual_delivery_date<pd.Timestamp(cutoff)).all()
    # A newly unmatured shipment must fail the build, not silently disappear.
    d.loc[d.order_date.eq(d.order_date.min()),'actual_delivery_date']=pd.Timestamp('2025-01-01')
    with pytest.raises(ValueError,match='Unmatured'):split_cohorts(d)


def test_threshold_supports_no_alert_policy():
    p=np.ones(10); t=lock_threshold(np.array([0,1]*5),p)
    assert t>1 and not (p>=t).any()


def test_model_excludes_unverified_external_features():
    m=service.get_model()
    assert not {'port_wx_severity','dest_wx_severity','wx_event_days','gscpi_lag1'} & set(m.num_cols)


def test_api_matches_saved_operations_predictions():
    from api.main import app
    d=pd.read_csv(FINAL/'test_predictions.csv').head(10)
    rows=json.loads(d.to_json(orient='records'))
    response=TestClient(app).post('/score',json={'shipments':rows})
    assert response.status_code==200
    assert np.max(abs(np.array([r['risk_probability'] for r in response.json()])-d.risk_probability))<1e-9


@pytest.mark.parametrize('change',[{'quantity':'bad'},{'shipping_service':'unknown'},{'supplier_late_rate_90d':2},{'scheduled_transit_days':-1}])
def test_invalid_inputs_rejected(change):
    rows=json.loads(pd.read_csv(FINAL/'test_predictions.csv').head(2).to_json(orient='records'))
    rows[1].update(change)
    with pytest.raises(ValueError):service.validate(rows)


def test_per_row_missing_fields_and_empty_batch():
    rows=json.loads(pd.read_csv(FINAL/'test_predictions.csv').head(2).to_json(orient='records'))
    rows[1].pop('quantity')
    with pytest.raises(ValueError):service.validate(rows)
    with pytest.raises(ValueError):service.validate([])


def test_budget_caps_and_inactive_route_sentinels():
    d=pd.read_csv(FINAL/'test_predictions.csv').head(100)
    rows=json.loads(d.to_json(orient='records'));result=service.recommend(rows)
    plan=pd.DataFrame(result['actions'])
    if not plan.empty:
        sel=plan[plan.selected_within_budget]
        assert sel.shipment_id.is_unique
        caps=d.groupby('receiver_id').receiver_budget_usd.min()
        for key,spent in sel.groupby('receiver_id').action_cost_usd.sum().items():assert spent<=caps[key]+.01
    inactive=d.head(1).copy();inactive['alternate_route_available']=0
    inactive['alternate_route_cost_usd']=-1;inactive['alternate_route_transit_days']=-1
    service.validate(json.loads(inactive.to_json(orient='records')),True)


def test_native_bts_matches_original_predictions():
    from chainmetry import bts_model
    d=pd.read_csv(C.PROCESSED/'bts_experiment/test.csv')
    saved=pd.read_csv(C.REPORTS/'chainmetry3/bts_experiment/test_predictions.csv')
    assert np.max(abs(bts_model.predict(d)-saved['CatBoost_BTS-enhanced_probability']))<1e-12
    assert bts_model.explanations(d.head(1))[0]
    assert verify_bts()['test_bts_weeks']==5


def test_refresh_failure_preserves_snapshot(tmp_path,monkeypatch):
    target=tmp_path/'weather.json';target.write_text('{"mode":"old"}')
    monkeypatch.setattr(weather_context,'PATH',target)
    def fail(*args,**kwargs):raise RuntimeError('source unavailable')
    monkeypatch.setattr(weather_context.nws,'fetch',fail)
    with pytest.raises(RuntimeError):weather_context.refresh()
    assert json.loads(target.read_text())['mode']=='old'


def test_weather_fixture_context_and_api_access(tmp_path,monkeypatch):
    monkeypatch.setattr(weather_context,'PATH',tmp_path/'weather.json')
    r=weather_context.refresh(C.ROOT/'tests/fixtures/nws_alerts_sample.json')
    assert r['mode']=='FIXTURE' and not r['weather_changes_score']
    from api.main import app
    monkeypatch.delenv('CHAINMETRY_REFRESH_TOKEN',raising=False)
    assert TestClient(app).post('/live/refresh').status_code==403


def test_psi_missing_samples_are_not_stable():
    with pytest.raises(ValueError):drift.psi(pd.Series(dtype=float),pd.Series([1]))
    assert drift.psi(pd.Series([0]*20),pd.Series([0]*20))==0
