"""Feature sets for the ablation ladder + leakage guard."""
import pandas as pd

CAT = ["transport_mode", "shipping_service", "product_category", "supplier_country",
       "receiver_priority", "dest_port_name"]
BASE_NUM = ["route_distance_km", "scheduled_transit_days", "quantity", "weight_kg", "shipment_value_usd",
            "supplier_base_lead_days", "historical_otif", "defect_rate_pct", "order_month", "eta_dow",
            "supplier_late_rate_90d", "lane_late_rate_90d"]
OPS_NUM = ["supplier_risk_score", "financial_stress_score", "supplier_monthly_capacity_units",
           "available_inventory_units", "inventory_shortage_flag", "expected_backorder_days",
           "port_congestion_index", "avg_port_wait_hours", "active_disruption_flag", "disruption_severity",
           "news_event_score"]
EXT_NUM = ["port_wx_severity", "dest_wx_severity", "wx_event_days", "gscpi_lag1"]  # REAL external

FEATURE_SETS = {
    "M0 Baseline": BASE_NUM,
    "M1 + Synthetic ops signals": BASE_NUM + OPS_NUM,
    "M2 + Real external signals": BASE_NUM + EXT_NUM,
    "M3 Chainmetry (full)": BASE_NUM + OPS_NUM + EXT_NUM,
}
FULL = "M3 Chainmetry (full)"

# Known only after the outcome, or derived from it -> never a predictor.
LEAKAGE = {"late_delivery", "delay_days", "delay_severity", "actual_delivery_date", "supplyshield_risk_score"}
TARGET = "late_delivery"

LABELS = {  # plain-English names for reason codes
    "supplier_risk_score": "supplier risk score", "historical_otif": "supplier historical OTIF",
    "defect_rate_pct": "supplier defect rate", "financial_stress_score": "supplier financial stress",
    "inventory_shortage_flag": "inventory shortage", "expected_backorder_days": "expected backorder days",
    "available_inventory_units": "available inventory", "port_congestion_index": "destination port congestion",
    "avg_port_wait_hours": "port wait hours", "disruption_severity": "active disruption severity",
    "active_disruption_flag": "active disruption", "news_event_score": "news/event risk",
    "port_wx_severity": "severe weather at destination port (NOAA/NWS)",
    "dest_wx_severity": "severe weather at receiver (NOAA/NWS)", "wx_event_days": "weather event days near ETA",
    "gscpi_lag1": "global supply-chain pressure (NY Fed)", "supplier_late_rate_90d": "supplier 90-day late rate",
    "lane_late_rate_90d": "lane 90-day late rate", "scheduled_transit_days": "scheduled transit days",
    "route_distance_km": "route distance", "shipping_service": "shipping service tier",
    "transport_mode": "transport mode", "receiver_priority": "receiver priority",
}


def design_matrix(df: pd.DataFrame, num_cols, columns=None) -> pd.DataFrame:
    assert not (set(num_cols) | set(CAT)) & LEAKAGE, "leakage column in feature set"
    X = pd.get_dummies(df[num_cols + CAT], columns=CAT, dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X.astype(float)


def base_feature(col: str) -> str:
    """Map a one-hot column back to its source feature (shipping_service_Standard -> shipping_service)."""
    for c in CAT:
        if col.startswith(c + "_"):
            return c
    return col
