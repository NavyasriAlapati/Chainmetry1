import csv
from pathlib import Path
import pytest
from chainmetry import alert_ai, cost_sensitivity as cs

ROOT=Path(__file__).resolve().parents[1]
S={'shipment_id':'S1','risk_probability':.7385,'alert':True,'reasons':[{'label':'Congestion','value':73.4,'impact':.5}]}
P={'actions':[{'shipment_id':'S1','selected_within_budget':True,'risk_now':.7385,'risk_after':.5526,'action_cost_usd':143.23,'receiver_budget_usd':200,'net_benefit_usd':42.60,'action':'Upgrade to Expedited'}]}

def test_baseline():
    r=alert_ai.compose(S,P,.29)
    assert r.mode=='Rule-based' and '73.85%' in r.text and '$143.23' in r.text and 'human approval' in r.text

def test_verified_llm():
    r=alert_ai.compose(S,P,.29,use_llm=True,provider=lambda _: '{"risk":1,"explanation":1,"action":1}')
    assert r.mode=='LLM-assisted' and '55.26%' in r.text

@pytest.mark.parametrize('bad',['not json','{"risk":0,"explanation":0,"action":9}','{"risk":true,"explanation":0,"action":0}','{"risk":0,"risk":1,"explanation":0,"action":0}','{"risk":0,"explanation":0,"action":0,"claim":"Guaranteed savings"}','{"risk":0}'])
def test_reject(bad):
    r=alert_ai.compose(S,P,.29,use_llm=True,provider=lambda _:bad)
    assert r.mode=='Rule-based fallback' and r.text==alert_ai.compose(S,P,.29).text

def test_failure():
    def fail(_): raise RuntimeError('secret')
    assert 'secret' not in alert_ai.compose(S,P,.29,use_llm=True,provider=fail).text

def test_no_action():
    s={**S,'risk_probability':.1,'alert':False,'reasons':[]}
    assert 'No positive-benefit action' in alert_ai.compose(s,{'actions':[]},.29).text

def test_bad_evidence():
    with pytest.raises(ValueError): alert_ai.compose({**S,'alert':False},P,.29)
    with pytest.raises(ValueError): alert_ai.compose(S,{'actions':[dict(P['actions'][0],receiver_budget_usd=1)]},.29)

def test_actual_saved_costs():
    with (ROOT/'reports/final/test_predictions.csv').open() as f: rows=list(csv.DictReader(f))
    y=[int(r['late_delivery']) for r in rows]; p=[float(r['risk_probability']) for r in rows]
    r=cs.evaluate(y,p,.29,1000,400)
    assert (r['fn'],r['fp'],r['alerts'])==(273,212,450)
    assert r['chainmetry']==357800 and r['alert_all']==416400 and r['alert_none']==511000
    assert r['reduction_pct']==pytest.approx(14.0730067243)
    assert cs.evaluate(y,p,.29,1000,200)['reduction_pct']<0
    assert len(cs.scenarios(y,p,.29,1000,400))==7

def test_zero_and_invalid():
    assert cs.evaluate([0,1],[.1,.29],.29,0,0)['reduction_pct'] is None
    with pytest.raises(ValueError): cs.evaluate([1],[float('nan')],.29,1,1)
    with pytest.raises(ValueError): cs.evaluate([1],[.5],.29,-1,1)


def test_real_shipment_integration():
    import json
    import pandas as pd
    from chainmetry import service
    d=pd.read_csv(ROOT/'reports/final/test_predictions.csv')
    rows=json.loads(d.loc[d.shipment_id.eq('SH006337')].to_json(orient='records'))
    model=service.get_model(); score=service.score(rows)[0]; plan=service.recommend(rows)
    result=alert_ai.compose(score,plan,model.threshold)
    assert '73.85%' in result.text and '55.26%' in result.text and '$143.23' in result.text
    rows[0]['receiver_budget_usd']=0
    assert 'No positive-benefit action' in alert_ai.compose(score,service.recommend(rows),model.threshold).text
