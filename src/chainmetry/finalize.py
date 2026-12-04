"""Verify and build from existing records. No data or outcome generation."""
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from . import config as C, features as F
from .model import ChainmetryModel, reason_text
from .simulate import rolling_late_rate
from .train import fit, expected_cost, cls_metrics
FINAL=C.REPORTS/'final'
MODEL=C.MODELS/'final/operations.joblib'
COHORTS={
 'train':(None,'2023-07-01','2023-10-01'),
 'tuning':('2023-10-01','2023-12-01','2024-03-01'),
 'calibration':('2024-03-01','2024-04-01','2024-07-01'),
 'policy':('2024-07-01','2024-08-01','2024-11-01'),
 'test':('2024-11-01',None,None)}
LIMITS=[
 'Shipment records and outcomes are synthetic; this is a research demonstration.',
 'Operational attributes are assumed available at order time; source event timestamps do not exist.',
 'Historical weather and GSCPI are excluded from the serving model pending as-of source verification.',
 'Earlier experiments inspected overlapping dates; this diagnostic rerun is not a fresh independent test.',
 'Rolling history updates with outcomes delivered before each order, while the model remains frozen.',
 'BTS experiments assume a seven-day publication lag and cover only five test observation weeks.',
 'Recommendation effects are associational estimates using assumed costs, not causal savings or carrier quotes.']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def split_cohorts(df):
 d=df.copy()
 for c in ['order_date','actual_delivery_date']:
  d[c]=pd.to_datetime(d[c],errors='raise')
  if d[c].isna().any():raise ValueError(f'Missing {c}')
 if not d.shipment_id.is_unique or not d.late_delivery.isin([0,1]).all():raise ValueError('Unique IDs and binary outcomes required')
 out,report={},{}
 for name,(start,end,cutoff) in COHORTS.items():
  mask=pd.Series(True,index=d.index)
  if start:mask &= d.order_date.ge(start)
  if end:mask &= d.order_date.lt(end)
  frame=d.loc[mask].copy()
  if len(frame)<30 or frame.late_delivery.nunique()!=2:raise ValueError(f'Insufficient cohort: {name}')
  if cutoff and not frame.actual_delivery_date.lt(cutoff).all():raise ValueError(f'Unmatured outcome in {name}; increase waiting period for entire cohort')
  out[name]=frame
  report[name]={'rows':len(frame),'first_order':str(frame.order_date.min().date()),'last_order':str(frame.order_date.max().date()),'outcomes_available_before':cutoff,'late_rate':float(frame.late_delivery.mean())}
 return out,report

def lock_threshold(y,p):
 grid=np.r_[np.round(np.arange(.05,1.001,.005),4),np.nextafter(1.,2.)]
 feasible=[float(t) for t in grid if (p>=t).mean()<=C.MAX_ALERT_RATE]
 return min(feasible,key=lambda t:expected_cost(y,p,t))

def metrics(y,p,t):
 y=np.asarray(y);p=np.asarray(p);cost=expected_cost(y,p,t)
 none=float(y.sum()*C.COST_MISSED_LATE);all_=float((y==0).sum()*C.COST_FALSE_ALERT)
 return {'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p)),
 'brier':float(brier_score_loss(y,p)),'at_threshold':cls_metrics(y,p,t),'threshold_exact':float(t),
 'expected_cost':cost,'alert_none_cost':none,'alert_all_cost':all_,
 'savings_vs_best_naive_pct':float(100*(1-cost/min(none,all_)))}

def verify_bts():
 target=C.REPORTS/'chainmetry3/bts_experiment'
 pred=pd.read_csv(target/'test_predictions.csv');test=pd.read_csv(C.PROCESSED/'bts_experiment/test.csv')
 comparison=pd.read_csv(target/'model_comparison.csv')
 if len(pred)!=len(test) or not pred.order_date.eq(test.order_date).all() or not pred.late_delivery.eq(test.late_delivery).all():raise ValueError('BTS predictions/test mismatch')
 result=[]
 for row in comparison.to_dict('records'):
  p=pred[f"{row['model']}_{row['variant']}_probability"].to_numpy();m=metrics(pred.late_delivery,p,row['threshold'])
  if not np.isclose(m['roc_auc'],row['roc_auc'],atol=1e-9):raise ValueError('BTS AUC mismatch')
  if not np.isclose(m['average_precision'],row['pr_auc'],atol=1e-9):raise ValueError('BTS AP mismatch')
  if not np.isclose(m['expected_cost'],row['estimated_cost']):raise ValueError('BTS cost mismatch')
  result.append({'model':row['model'],'variant':row['variant'],**m})
 port=pd.read_csv(C.EXTERNAL/'bts_container_waiting_validated.csv');joined=pd.read_csv(C.PROCESSED/'chainmetry3_bts_joined.csv')
 matched=joined.port_data_available.astype(str).str.lower().eq('true')
 if not (pd.to_datetime(joined.loc[matched,'available_date'])<=pd.to_datetime(joined.loc[matched,'order_date'])).all():raise ValueError('Future BTS observations')
 return {'prediction_rows':len(pred),'verified_comparisons':result,
 'alignment_check':'Dates/outcomes match; original predictions have no shipment IDs.',
 'port_records':len(port),'quality_exceptions':int(port.data_quality_status.ne('VALID').sum()),
 'joined_rows':len(joined),'fresh_matches':int(matched.sum()),'test_bts_weeks':int(test.date.nunique()),
 'release_lag_days_assumed':7,'status':'Historical experiment with simulated weather/GSCPI.'}

def run():
 FINAL.mkdir(parents=True,exist_ok=True);before=sha(C.MODEL_READY_FILE)
 d=pd.read_csv(C.MODEL_READY_FILE,parse_dates=['order_date','actual_delivery_date'])
 for col,key in [('supplier_late_rate_90d','supplier_id'),('lane_late_rate_90d','lane')]:d[col]=rolling_late_rate(d,key)
 part,counts=split_cohorts(d);tr,tune,cal,policy,test=[part[k] for k in COHORTS];result={};champion=None
 for name,cols in [('baseline',F.BASE_NUM),('operations',F.BASE_NUM+F.OPS_NUM)]:
  booster,columns=fit(tr,tune,cols);matrix=lambda frame:F.design_matrix(frame,cols,columns)
  iso=IsotonicRegression(out_of_bounds='clip').fit(booster.predict_proba(matrix(cal))[:,1],cal.late_delivery)
  vp=iso.predict(booster.predict_proba(matrix(policy))[:,1]);t=lock_threshold(policy.late_delivery.to_numpy(),vp)
  bundle=ChainmetryModel(booster,columns,cols,iso,t,meta={'offline_demo':True,'profile':'operations_only_mature_cohorts',
   'prediction_time':'order_date','excluded_features':F.EXT_NUM,'data_sha256':before,'feature_availability':'Assumed operational inputs; synthetic outcomes'})
  p=bundle.proba(test);result[name]=metrics(test.late_delivery,p,t);result[name]['policy_alert_rate']=float((vp>=t).mean())
  if name=='operations':champion=bundle
 p=champion.proba(test);out=test.copy();out['risk_probability']=p.astype(float);out['risk_band']=champion.band(p);out['alert']=(p>=champion.threshold).astype(int)
 out['top_reasons']=[reason_text(x) for x in champion.reasons(test)];out.to_csv(FINAL/'test_predictions.csv',index=False)
 from .prescribe import recommend
 recommend(champion,test.head(100)).to_csv(FINAL/'example_action_plan.csv',index=False)
 champion.save(MODEL);tr[champion.num_cols].to_csv(FINAL/'training_reference.csv',index=False)
 (FINAL/'sample_request.json').write_text(json.dumps({'shipments':json.loads(test.head(2).to_json(orient='records',date_format='iso'))},indent=2))
 report={'profile':'operations_only_mature_cohorts','data_rows':len(d),'stages':counts,'results':result,
 'unused_waiting_period_rows':len(d)-sum(len(x) for x in part.values()),'excluded_features':F.EXT_NUM,'chosen_model':'operations (predeclared)',
 'costs':{'missed_late':C.COST_MISSED_LATE,'false_alert':C.COST_FALSE_ALERT,'policy_alert_cap':C.MAX_ALERT_RATE},
 'bts':verify_bts(),'limitations':LIMITS,'source_sha256':before,
 'environment':{k:importlib.metadata.version(k) for k in ['pandas','numpy','scikit-learn','xgboost','shap','catboost']},'python':platform.python_version()}
 if sha(C.MODEL_READY_FILE)!=before:raise RuntimeError('Input data changed')
 (FINAL/'metrics.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report

if __name__=='__main__':run()
