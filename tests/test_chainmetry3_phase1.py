import sys
from pathlib import Path
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from chainmetry3.port_data import normalize_port_table, asof_port_join

def test_ingestion_validates_true_measurements():
    src=pd.DataFrame({'Port Name':['Los Angeles','Los Angeles'], 'Week Ending':['2024-01-01','2024-01-08'], 'Vessel Calls':[10,12]})
    result=normalize_port_table(src)
    assert len(result)==2
    assert result['vessel_calls'].tolist()==[10,12]
    assert result['berth_hours'].isna().all()

def test_missing_required_columns_rejected():
    with pytest.raises(ValueError):
        normalize_port_table(pd.DataFrame({'city':['LA'],'number':[123]}))

def test_no_future_data_leakage_and_age_limit():
    ports=normalize_port_table(pd.DataFrame({'port':['A','A'],'observed_date':['2024-01-02','2024-02-10'],'vessel_calls':[4,99]}))
    shipments=pd.DataFrame({'dest_port_name':['A','A','A','B'],'order_date':['2024-01-10','2024-02-12','2024-04-20','2024-02-12']})
    out=asof_port_join(shipments,ports,max_age_days=30)
    assert out['vessel_calls'].iloc[0]==4
    assert out['vessel_calls'].iloc[1]==99
    assert pd.isna(out['vessel_calls'].iloc[2])
    assert pd.isna(out['vessel_calls'].iloc[3])
    assert out['bts_match_found'].tolist()==[True,True,False,False]
