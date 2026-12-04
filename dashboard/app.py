"""Unified capstone dashboard: python -m streamlit run dashboard/app.py."""
import json
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from chainmetry import config as C, service, prescribe, drift, alert_ai, cost_sensitivity
from chainmetry.finalize import FINAL, MODEL

st.set_page_config(page_title='Chainmetry Risk Intelligence',page_icon='🚢',layout='wide')

@st.cache_data(ttl=30)
def load_json(path):
    f=Path(path)
    return json.loads(f.read_text()) if f.exists() else None

@st.cache_data(ttl=30)
def load_csv(path):
    try:return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:return pd.DataFrame()

def records(df):
    return json.loads(df.to_json(orient='records',date_format='iso'))

st.title('Chainmetry 4.0: Supply-Chain Risk Intelligence')
st.caption('Capstone demonstration using synthetic shipment outcomes and historical port observations')
report=load_json(FINAL/'metrics.json')
if not report or not MODEL.exists():
    st.error('Final artifacts missing. Run PYTHONPATH=src python -m chainmetry.finalize from the project folder.')
    st.stop()
try:model=service.get_model()
except Exception as exc:
    st.error(f'Cannot load the serving model: {exc}. Install requirements-locked.txt or rebuild with the current Python environment.')
    st.stop()
scored=load_csv(FINAL/'test_predictions.csv')
metrics=report['results']['operations']
summary,risk,evidence,ports,weather,method,assistant,sensitivity=st.tabs(['Overview','Shipment risk & actions','Model evidence','BTS port intelligence','Weather context','Data & method','AI alert assistant','Cost sensitivity'])
with summary:
    a,b,c,d=st.columns(4)
    a.metric('Existing shipment records',f"{report['data_rows']:,}")
    b.metric('Final test shipments',f"{len(scored):,}")
    c.metric('Operations-model ROC-AUC',f"{metrics['roc_auc']:.3f}")
    d.metric('Locked alert threshold',f"{model.threshold:.3f}")
    st.write('Prioritize shipment risk, inspect contributing factors and compare estimated mitigation actions within a receiver budget.')
    st.info('The serving model uses operational attributes. Historical weather and GSCPI are excluded until prediction-time availability can be verified. Live alerts appear separately as context.')
    st.subheader('Available capabilities')
    st.write('Calibrated XGBoost scoring and SHAP reasons; budget-aware action scenarios; verified historical BTS comparisons; shared FastAPI inference; drift diagnostics.')
    st.caption('BTS challenger AUC and serving-model AUC use different periods and protocols. They are not a head-to-head model comparison.')
with risk:
    st.subheader('Historical shipment risk explorer')
    st.caption('Records are from the final historical test cohort. These are not current customer orders.')
    if scored.empty:
        st.warning('No saved test predictions available. Rebuild final artifacts.')
    else:
        c1,c2=st.columns(2)
        band=c1.multiselect('Risk bands',['HIGH','ELEVATED','LOW'],default=['HIGH','ELEVATED','LOW'])
        selected_ports=c2.multiselect('Destination ports',sorted(scored.dest_port_name.dropna().unique()))
        view=scored[scored.risk_band.isin(band)].copy()
        if selected_ports:view=view[view.dest_port_name.isin(selected_ports)]
        st.dataframe(view[['shipment_id','dest_port_name','shipping_service','risk_probability','risk_band','late_delivery','top_reasons']].sort_values('risk_probability',ascending=False),hide_index=True)
        st.download_button('Download filtered scored shipments',view.to_csv(index=False),'scored_shipments.csv','text/csv')
        st.subheader('Inspect a shipment and estimate alternatives')
        selected=st.selectbox('Shipment ID',scored.shipment_id.tolist())
        row=scored.loc[scored.shipment_id.eq(selected)].copy()
        response=service.score(records(row))[0]
        st.metric('Calibrated late-delivery risk',f"{response['risk_probability']:.1%}")
        st.dataframe(pd.DataFrame(response['reasons']),hide_index=True)
        budget=st.number_input('Scenario receiver budget (USD)',min_value=0.,value=float(row.receiver_budget_usd.iloc[0]),step=50.)
        row['receiver_budget_usd']=budget
        plan=service.recommend(records(row))
        if not plan['actions']:st.info('No positive modeled net-benefit action for this shipment at the locked threshold.')
        else:st.dataframe(pd.DataFrame(plan['actions']),hide_index=True)
        st.caption(plan['interpretation'])
        st.caption('Costs use documented tier multipliers and a $75 handling assumption. Shared receiver budgets use the lowest supplied budget; selection is greedy, not a global optimum.')
        if st.button('Check distribution drift for filtered shipments'):
            reference=load_csv(FINAL/'training_reference.csv')
            if view.empty:st.warning('Select at least one shipment.')
            else:
                cols=['supplier_risk_score','port_congestion_index','scheduled_transit_days']
                st.dataframe(pd.DataFrame([{'feature':c,'PSI':drift.psi(reference[c],view[c])} for c in cols]),hide_index=True)
                st.caption('Compares your filtered historical selection to the training cohort only. This is not a live performance measurement.')
with evidence:
    st.subheader('Final operations-only diagnostic evaluation')
    rows=[]
    for name,result in report['results'].items():
        rows.append({'configuration':name,'ROC-AUC':result['roc_auc'],'Average precision':result['average_precision'],
            'Brier':result['brier'],'Precision':result['at_threshold']['precision'],'Recall':result['at_threshold']['recall'],
            'Threshold':result['threshold_exact'],'Simulated cost (USD)':result['expected_cost']})
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.dataframe(pd.DataFrame(report['stages']).T,hide_index=False)
    st.caption('Date-defined cohorts have waiting periods. Every outcome must mature before the next fitted stage; slow shipments are not selectively dropped. Waiting-period rows are omitted from fitted cohorts.')
    if not scored.empty:
        from sklearn.metrics import roc_curve, precision_recall_curve
        a,b=st.columns(2)
        fpr,tpr,_=roc_curve(scored.late_delivery,scored.risk_probability)
        a.plotly_chart(px.line(x=fpr,y=tpr,labels={'x':'False positive rate','y':'True positive rate'},title='Operations model ROC'),width="stretch")
        precision,recall,_=precision_recall_curve(scored.late_delivery,scored.risk_probability)
        b.plotly_chart(px.line(x=recall,y=precision,labels={'x':'Recall','y':'Precision'},title='Operations model precision–recall'),width="stretch")
    st.subheader('Verified historical BTS experiment')
    bts=load_csv(C.REPORTS/'chainmetry3/bts_experiment/model_comparison.csv')
    st.dataframe(bts,hide_index=True)
    original=load_json(FINAL/'original_bts_model_verification.json')
    if original:st.caption(f"Original CatBoost bundle independently reproduced: AUC {original['roc_auc']:.5f}; {original['rows']} test rows under sklearn {original['sklearn']}.")
    uncertainty=load_csv(C.REPORTS/'chainmetry3/bts_experiment/bts_auc_lift_uncertainty.csv')
    st.dataframe(uncertainty,hide_index=True)
    st.subheader('Inspect the saved BTS challenger')
    bts_test=load_csv(C.PROCESSED/'bts_experiment/test.csv')
    if not bts_test.empty:
        from chainmetry import bts_model
        selected_bts=st.selectbox('Historical BTS test shipment',bts_test.shipment_id.tolist())
        bts_row=bts_test[bts_test.shipment_id.eq(selected_bts)]
        bp=bts_model.predict(bts_row)[0]
        st.metric('Historical BTS challenger probability',f"{bp:.1%}")
        st.dataframe(pd.DataFrame(bts_model.explanations(bts_row)[0]),hide_index=True)
        st.caption('Original CatBoost classifier exported in native format, with the original one-hot schema. Explains raw model log odds, not a causal effect.')
    st.warning('The BTS experiment retains retrospective weather inputs and synthetic labels. Its 0.73036 AUC is a historical experimental result, not the serving model or validated future-shipment accuracy.')
with ports:
    st.subheader('Historical BTS port intelligence')
    port=load_csv(C.EXTERNAL/'bts_container_waiting_validated.csv')
    if port.empty:st.warning('BTS data unavailable.')
    else:
        port['date']=pd.to_datetime(port.date);port=port.sort_values('date')
        names={'All U.S. ports':'us_total_waiting','Los Angeles–Long Beach':'la_lb_waiting','Savannah':'savannah_waiting','Other ports':'other_ports_waiting'}
        group=st.selectbox('Port group',list(names));metric=names[group]
        a,b,c=st.columns(3)
        a.metric('Latest historical count',int(port[metric].iloc[-1]))
        b.metric('Historical observations',len(port));c.metric('Source quality exceptions',int(port.data_quality_status.ne('VALID').sum()))
        st.caption(f"Observation period: {port.date.min().date()} to {port.date.max().date()}. Latest means latest in this dataset, not current conditions.")
        st.plotly_chart(px.line(port,x='date',y=metric,title=f'{group}: ships waiting'),width="stretch")
        st.dataframe(port[port.data_quality_status.ne('VALID')],hide_index=True)
        st.download_button('Download original validated BTS observations',port.to_csv(index=False),'bts_validated.csv','text/csv')
        st.caption('Original source counts remain unchanged. Four-observation rolling statistics are not necessarily exactly four calendar weeks. Publication lag remains an assumption.')
with weather:
    st.subheader('NWS weather context')
    st.info('These alerts do not change the operations-only score. No active alert is not evidence of safe weather.')
    if st.button('Refresh current NWS alerts'):
        from chainmetry.weather_context import refresh
        try:
            with st.spinner('Fetching active alerts for project states...'):refresh()
            st.cache_data.clear()
        except Exception as exc:st.error(f'Weather refresh failed; retaining the saved snapshot. {exc}')
    snapshot=load_json(FINAL/'weather.json')
    if snapshot:
        st.caption(f"Source mode: {snapshot['mode']}; fetched at {snapshot['fetched_at']}")
        timestamp=pd.to_datetime(snapshot['fetched_at'],utc=True)
        age=pd.Timestamp.now('UTC')-timestamp
        if snapshot['mode']!='NWS_LIVE':st.warning('Fixture demonstration. This is not a live weather snapshot.')
        elif age>pd.Timedelta(hours=6):st.warning('Weather snapshot is older than six hours. Refresh before treating alerts as current.')
        st.dataframe(pd.DataFrame(snapshot['alerts']),hide_index=True)
    else:st.caption('No snapshot loaded. Click refresh to fetch active alerts. NWS_CONTACT can supply an optional contact email. Network access is required.')
with method:
    st.subheader('Data, assumptions and reproducibility')
    st.write('Shipments and outcomes: synthetic. BTS port counts: user-supplied historical export. Legacy weather/GSCPI: simulated in the uploaded artifacts. NWS: current only after a successful refresh.')
    st.json(report['costs'])
    for limitation in report['limitations']:st.write('• '+limitation)
    st.caption('See README.md, FINAL_HANDOVER.md and reports/final/metrics.json for exact protocols and results. No new synthetic datasets are generated by the final notebook.')

with assistant:
    st.subheader('Grounded shipment alert assistant')
    st.caption('Synthetic records only. LLM chooses approved sentence variants; it cannot change scores, facts or actions. No automatic execution.')
    if not scored.empty:
        assistant_ids=scored.shipment_id.tolist()
        aid=st.selectbox('Assistant shipment ID',assistant_ids,index=assistant_ids.index('SH006337') if 'SH006337' in assistant_ids else 0,key='ai_id')
        ar=scored.loc[scored.shipment_id.eq(aid)].copy()
        ab=st.number_input('Assistant receiver budget (USD)',min_value=0.,value=float(ar.receiver_budget_usd.iloc[0]),step=50.,key='ai_budget')
        ar['receiver_budget_usd']=ab
        asc=service.score(records(ar))[0]; ap=service.recommend(records(ar))
        baseline=alert_ai.compose(asc,ap,model.threshold)
        st.write('**Rule-based baseline**'); st.text(baseline.text)
        st.dataframe(pd.DataFrame(asc['reasons']),hide_index=True)
        provider_name=alert_ai.configured_provider()
        st.caption('Configured provider: '+provider_name)
        if provider_name == 'gemini':
            st.caption('Google free-tier requests may be used to improve its products. Synthetic evidence only.')
        consent=st.checkbox('Allow approved synthetic evidence to be sent to the configured '+provider_name+' model',key='ai_consent')
        if st.button('Generate verified AI alert',disabled=not consent):
            result=alert_ai.compose(asc,ap,model.threshold,use_llm=True)
            st.write(result.mode+' — '+result.verification); st.text(result.text)
            if result.mode == 'LLM-assisted': st.caption('Provider: '+provider_name)
        st.caption('No live LLM evaluation or planner preference study is claimed. Without credentials, the rule-based baseline works offline.')
with sensitivity:
    st.subheader('Fixed-threshold cost sensitivity')
    st.caption('Historical synthetic outcomes; hypothetical costs, not measured savings. The serving threshold remains unchanged.')
    if not scored.empty:
        costs=report['costs']; cap=costs['policy_alert_cap']
        m=st.number_input('Missed-delay cost (USD)',min_value=0.,value=float(costs['missed_late']),step=50.)
        f=st.number_input('False-alert cost (USD)',min_value=0.,value=float(costs['false_alert']),step=50.)
        r=cost_sensitivity.evaluate(scored.late_delivery,scored.risk_probability,model.threshold,m,f,cap)
        a,b,c=st.columns(3)
        a.metric('Chainmetry policy',f"${r['chainmetry']:,.0f}"); b.metric('Alert all',f"${r['alert_all']:,.0f}"); c.metric('Alert none',f"${r['alert_none']:,.0f}")
        st.metric('Reduction vs cheapest naive reference', 'Undefined (zero reference cost)' if r['reduction_pct'] is None else f"{r['reduction_pct']:.2f}%")
        st.write(f"Alert rate: {r['alert_rate']:.2%}; capacity reference: {cap:.0%}. Alert-all exceeds the original cap.")
        st.plotly_chart(px.bar(x=['Chainmetry','Alert all','Alert none'],y=[r['chainmetry'],r['alert_all'],r['alert_none']],labels={'x':'Policy','y':'Modeled cost (USD)'}),width='stretch')
        table=pd.DataFrame(cost_sensitivity.scenarios(scored.late_delivery,scored.risk_probability,model.threshold,costs['missed_late'],costs['false_alert'],cap))
        st.dataframe(table[['missed','false_alert','chainmetry','alert_all','alert_none','reduction_pct']],hide_index=True)
        st.download_button('Download sensitivity scenarios',table.to_csv(index=False),'cost_sensitivity.csv','text/csv')
