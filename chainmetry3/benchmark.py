"""Fair LightGBM vs CatBoost vs XGBoost baseline benchmark.

Uses existing *synthetic labeled* Chainmetry samples; NEVER labels these as
real shipment outcomes. Time splits and preprocessing follow v2. Models are
selected on validation and evaluated once on chronological test data.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, precision_score, recall_score, f1_score
from sklearn.isotonic import IsotonicRegression

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from chainmetry import features as F, config as C
from chainmetry.train import split, pick_threshold, expected_cost


def build_models():
    missing=[]; models={}
    try:
        from xgboost import XGBClassifier
        models['XGBoost']=XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.04,subsample=.85,colsample_bytree=.85,n_jobs=2,random_state=42,eval_metric='logloss')
    except ImportError: missing.append('xgboost')
    try:
        from lightgbm import LGBMClassifier
        models['LightGBM']=LGBMClassifier(n_estimators=300,max_depth=-1,num_leaves=15,learning_rate=.04,verbosity=-1,n_jobs=2,random_state=42)
    except ImportError: missing.append('lightgbm')
    try:
        from catboost import CatBoostClassifier
        models['CatBoost']=CatBoostClassifier(iterations=300,depth=5,learning_rate=.04,verbose=False,thread_count=2,random_seed=42,allow_writing_files=False)
    except ImportError: missing.append('catboost')
    if missing:
        raise ImportError('Install benchmark dependencies: pip install '+' '.join(missing))
    return models

def compare(data: pd.DataFrame):
    data=data.copy()
    data['order_date']=pd.to_datetime(data['order_date'])
    tr,va,te=split(data)
    if min(len(tr),len(va),len(te))<10:
        raise ValueError('Insufficient data for chronological train / validation / test split')
    cols=F.FEATURE_SETS[F.FULL]
    Xtr=F.design_matrix(tr,cols)
    Xva=F.design_matrix(va,cols,columns=Xtr.columns)
    Xte=F.design_matrix(te,cols,columns=Xtr.columns)
    ytr,yva,yte=[x[F.TARGET].to_numpy() for x in (tr,va,te)]
    if any(len(set(y))<2 for y in (ytr,yva,yte)):
        raise ValueError('Each temporal split must contain both delivery classes')
    results=[]
    for name,model in build_models().items():
        tic=time.perf_counter()
        model.fit(Xtr,ytr)
        duration=time.perf_counter()-tic
        pva=model.predict_proba(Xva)[:,1]
        calibrator=IsotonicRegression(out_of_bounds='clip').fit(pva,yva)
        pva_cal=calibrator.predict(pva)
        threshold,_,_=pick_threshold(yva,pva_cal)
        tic=time.perf_counter()
        ptest=calibrator.predict(model.predict_proba(Xte)[:,1])
        latency_ms=1000*(time.perf_counter()-tic)/len(te)
        prediction=(ptest>=threshold)
        cost=expected_cost(yte,ptest,threshold)
        naive=min(float(yte.sum()*C.COST_MISSED_LATE),float((1-yte).sum()*C.COST_FALSE_ALERT))
        results.append({'model':name,'test_roc_auc':round(float(roc_auc_score(yte,ptest)),4),
                        'test_pr_auc':round(float(average_precision_score(yte,ptest)),4),
                        'test_brier':round(float(brier_score_loss(yte,ptest)),4),
                        'precision':round(float(precision_score(yte,prediction,zero_division=0)),4),
                        'recall':round(float(recall_score(yte,prediction,zero_division=0)),4),
                        'f1':round(float(f1_score(yte,prediction,zero_division=0)),4),
                        'threshold_from_validation':round(float(threshold),3),
                        'alert_rate':round(float(prediction.mean()),4),
                        'test_expected_cost':round(float(cost),2),
                        'savings_vs_naive_percent':round(float(100*(1-cost/naive)),2) if naive else None,
                        'train_seconds':round(duration,3),'prediction_ms_per_record':round(latency_ms,4)})
    metrics_file=ROOT/'reports/metrics.json'
    input_mode=(json.loads(metrics_file.read_text()).get('DATA_MODE','UNKNOWN') if metrics_file.exists() else 'UNKNOWN')
    return pd.DataFrame(results),{'data_mode':'SYNTHETIC shipment and simulated outcome labels, with external signals from existing dataset',
        'existing_project_data_mode':input_mode,
        'split_counts':{'train':len(tr),'validation':len(va),'test':len(te)},
        'split_policy':'Existing Chainmetry chronological split; validation-only calibration/threshold selection',
        'no_real_arrival_labels':True,
        'note':'Benchmark is not proof of actual vessel or shipment arrival forecasting accuracy.'}

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--input',default=str(ROOT/'data/processed/chainmetry_20k_model_ready.csv'))
    a.add_argument('--output-dir',default=str(ROOT/'reports/chainmetry3'))
    args=a.parse_args()
    res,manifest=compare(pd.read_csv(args.input))
    target=Path(args.output_dir);target.mkdir(parents=True,exist_ok=True)
    res.to_csv(target/'model_comparison.csv',index=False)
    (target/'benchmark_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(res.to_string(index=False));print('Saved to',target)
if __name__=='__main__':main()
