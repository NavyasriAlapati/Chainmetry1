
import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/external/bts_container_waiting_validated.csv"

st.set_page_config(
    page_title="Chainmetry 3.0 | Port Intelligence",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Chainmetry 3.0 — Real Port Intelligence")
st.caption(
    "Historical U.S. container ships awaiting berth | "
    "BTS data, July 2021–September 2023"
)

if not DATA.exists():
    st.error("Validated BTS dataset not found.")
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(DATA, parse_dates=["date"]).sort_values("date")

df = load_data()

st.info(
    "This dashboard displays historical observed port congestion. "
    "It does not represent live 2026 port conditions or measured "
    "shipment delivery outcomes."
)

port_options = {
    "All U.S. ports": "us_total_waiting",
    "Los Angeles–Long Beach": "la_lb_waiting",
    "Savannah": "savannah_waiting",
    "All other ports (aggregate)": "other_ports_waiting"
}

selected = st.selectbox("Select port group", list(port_options))
metric = port_options[selected]

latest = df.iloc[-1]
previous = df.iloc[-2]

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest observed ships waiting", int(latest[metric]))
c2.metric(
    "Change vs prior observation",
    int(latest[metric] - previous[metric])
)
c3.metric("Historical observations", len(df))
c4.metric(
    "Data quality exceptions",
    int((df["data_quality_status"] != "VALID").sum())
)

st.subheader("Historical congestion trend")

fig = px.line(
    df,
    x="date",
    y=metric,
    title=f"{selected}: ships awaiting berth"
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Port group comparison")

long_df = df.melt(
    id_vars="date",
    value_vars=[
        "la_lb_waiting",
        "savannah_waiting",
        "other_ports_waiting"
    ],
    var_name="port_group",
    value_name="ships_waiting"
)

fig2 = px.line(
    long_df,
    x="date",
    y="ships_waiting",
    color="port_group"
)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Four-week congestion trend")

rolling = df[["date", metric]].copy()
rolling["four_week_avg"] = (
    rolling[metric].rolling(4, min_periods=1).mean()
)

fig3 = px.line(
    rolling,
    x="date",
    y=[metric, "four_week_avg"]
)
st.plotly_chart(fig3, use_container_width=True)

st.subheader("Data quality monitoring")

st.dataframe(
    df[df["data_quality_status"] != "VALID"][
        [
            "date",
            "us_total_waiting",
            "regional_sum",
            "total_difference",
            "data_quality_status"
        ]
    ],
    use_container_width=True
)

st.caption(
    "Source: U.S. Bureau of Transportation Statistics. "
    "The February 1, 2022 aggregate mismatch is flagged, "
    "not automatically corrected."
)
