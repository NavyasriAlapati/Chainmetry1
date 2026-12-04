"""Ingest *real*, user-downloaded US DOT BTS port performance CSV data.

Does not fabricate observations or infer shipment delivery outcomes.
Input expected: port, observation date, and a measured berth-time/call-count
column. Official BTS exports may use differing headers; alias or rename them.
"""
from pathlib import Path
import json
import re
import pandas as pd

ALIASES = {
    'port': ['port', 'port_name', 'port name', 'portname'],
    'observed_date': ['observed_date', 'date', 'week', 'week_start', 'week ending', 'week_ending', 'month', 'period'],
    'berth_hours': ['berth_hours', 'average_berthing_hours', 'average berthing hours', 'avg_berth_hours', 'mean_berth_hours', 'average berth time hours'],
    'vessel_calls': ['vessel_calls', 'calls', 'call_count', 'vessel call count', 'number_of_calls', 'vessel calls'],
}

def _key(v):
    return re.sub(r'[^a-z0-9]+','_',str(v).strip().lower()).strip('_')

def normalize_port_table(frame: pd.DataFrame, source: str = 'BTS user-provided export') -> pd.DataFrame:
    if frame.empty:
        raise ValueError('Port CSV is empty')
    f = frame.rename(columns={col: _key(col) for col in frame.columns}).copy()
    mapping = {}
    for canonical, names in ALIASES.items():
        choices = [_key(a) for a in names]
        matched = next((c for c in choices if c in f.columns), None)
        if matched:
            mapping[matched] = canonical
    f = f.rename(columns=mapping)
    required = {'port','observed_date'}
    if not required.issubset(f.columns):
        raise ValueError(f'Missing required columns {sorted(required-set(f.columns))}; input columns: {list(frame.columns)}. Rename CSV headers to port, observed_date, berth_hours, vessel_calls.')
    if not ({'berth_hours','vessel_calls'} & set(f.columns)):
        raise ValueError('Need at least one measured metric: berth_hours or vessel_calls; do not invent values')
    f['port'] = f['port'].astype('string').str.strip().str.upper()
    f['observed_date'] = pd.to_datetime(f['observed_date'], errors='coerce', utc=True).dt.tz_localize(None)
    for c in ['berth_hours','vessel_calls']:
        if c not in f:
            f[c] = float('nan')
        f[c] = pd.to_numeric(f[c], errors='coerce')
        f.loc[f[c]<0,c] = float('nan')
    f = f.dropna(subset=['port','observed_date'])
    f = f[f.port.str.len().fillna(0)>0]
    f = f.dropna(subset=['berth_hours','vessel_calls'], how='all')
    if f.empty:
        raise ValueError('No valid real port observations remain after validation')
    f = f.sort_values(['port','observed_date']).drop_duplicates(['port','observed_date'], keep='last')
    f['source'] = source
    return f[['port','observed_date','berth_hours','vessel_calls','source']].reset_index(drop=True)

def save_port_export(input_path, output_dir):
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in ('.csv','.xlsx'):
        raise ValueError('Use a CSV or XLSX exported from the official portal')
    frame = pd.read_csv(path) if path.suffix.lower()=='.csv' else pd.read_excel(path)
    normalized = normalize_port_table(frame, source=f'USER_SUPPLIED_BTS_EXPORT:{path.name}')
    out = Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    target = out/'bts_port_performance.csv'; normalized.to_csv(target,index=False)
    meta = {'source_file': path.name,'source_claim':'User-supplied official BTS export; authenticity requires source verification',
            'records': len(normalized),'ports': int(normalized.port.nunique()),
            'date_min': str(normalized.observed_date.min().date()),'date_max':str(normalized.observed_date.max().date()),
            'missing_berth_hours': int(normalized.berth_hours.isna().sum()),
            'missing_vessel_calls': int(normalized.vessel_calls.isna().sum())}
    (out/'bts_ingestion_manifest.json').write_text(json.dumps(meta,indent=2))
    return target, meta

def asof_port_join(shipments: pd.DataFrame, ports: pd.DataFrame,
                   shipment_port='dest_port_name', prediction_date='order_date',
                   max_age_days=45) -> pd.DataFrame:
    """As-of join using only measurements on/before prediction time.

    Matching depends on identical normalized port names; provide a verified
    mapping before interpreting low matching coverage. Never backward-fill.
    """
    required = {shipment_port,prediction_date}
    if not required.issubset(shipments):
        raise ValueError(f'Shipments missing {required-set(shipments.columns)}')
    s=shipments.copy().reset_index(drop=True)
    s['_record_order']=range(len(s))
    s['_join_port']=s[shipment_port].astype('string').str.strip().str.upper()
    s['_join_date']=pd.to_datetime(s[prediction_date],errors='coerce',utc=True).dt.tz_localize(None)
    p=ports.copy()
    p['_join_port']=p['port'].astype('string').str.strip().str.upper()
    p['_join_date']=pd.to_datetime(p['observed_date'],errors='coerce',utc=True).dt.tz_localize(None)
    p=p.dropna(subset=['_join_date','_join_port'])
    left=s.sort_values('_join_date')
    right=p.sort_values('_join_date')
    valid=left.dropna(subset=['_join_date','_join_port'])
    match=pd.merge_asof(valid,right[['_join_port','_join_date','berth_hours','vessel_calls']].rename(columns={'_join_date':'bts_observed_date'}).sort_values('bts_observed_date'),
                        left_on='_join_date',right_on='bts_observed_date',by='_join_port',direction='backward',
                        tolerance=pd.Timedelta(days=max_age_days))
    cols=['_record_order','bts_observed_date','berth_hours','vessel_calls']
    out=s.merge(match[cols],on='_record_order',how='left',validate='one_to_one').sort_values('_record_order')
    out['bts_match_found']=out.bts_observed_date.notna()
    out['bts_observation_age_days']=(out['_join_date']-out.bts_observed_date).dt.total_seconds()/86400
    return out.drop(columns=['_record_order','_join_port','_join_date'])
