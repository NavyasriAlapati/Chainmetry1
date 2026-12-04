"""Step 1 - repair the team's 50K synthetic file into a clean 20K file.

Fixes:
  1. Future dates      -> shift every date back DATE_SHIFT_YEARS (all orders now historical).
  2. Size              -> stratified 20K sample (late-rate preserved).
  3. Leakage           -> drop `supplyshield_risk_score` (built from the label's own drivers);
                          move `delay_days`, `delay_severity` to the end as outcome columns.
  4. Nulls             -> alternate-route nulls are structural (no alternate route) -> explicit encoding.
  5. Fake weather      -> rename to `weather_severity_index_synthetic` (replaced by real NOAA in step 2).
  6. Opaque port IDs   -> real port names + states so external data can be joined.
  7. Mode/service clash -> 'Air Freight' service on Ocean shipments renamed to the 'Priority' handling tier.
"""
import pandas as pd

from . import config as C

OUTCOMES = ["late_delivery", "delay_days", "delay_severity"]


def fix(src=C.TEAM_RAW_FILE, n=C.N_ROWS, seed=C.SEED) -> pd.DataFrame:
    df = pd.read_csv(src)

    for col in ["order_date", "ship_date"]:
        df[col] = pd.to_datetime(df[col]) - pd.DateOffset(years=C.DATE_SHIFT_YEARS)

    df = (df.groupby("late_delivery", group_keys=False)
            .sample(frac=n / len(df), random_state=seed)
            .sort_values("order_date").reset_index(drop=True))

    df = df.drop(columns=["supplyshield_risk_score"])
    # "Air Freight" appeared on 1,194 Ocean shipments and transit days never vary by service ->
    # the column is a handling-priority tier, not a mode. Rename the contradictory label.
    df["shipping_service"] = df["shipping_service"].replace({"Air Freight": "Priority"})
    df = df.rename(columns={"weather_severity_index": "weather_severity_index_synthetic"})

    no_alt = df["alternate_route_available"].eq(0)
    df.loc[no_alt, ["alternate_route_cost_usd", "alternate_route_transit_days"]] = -1  # sentinel: no route

    df["origin_port_name"] = df["origin_port_id"].map(C.ORIGIN_PORTS)
    df["dest_port_name"] = df["destination_port_id"].map(lambda p: C.DEST_PORTS[p][0])
    df["dest_port_state"] = df["destination_port_id"].map(lambda p: C.DEST_PORTS[p][1])
    df["eta_date"] = df["ship_date"] + pd.to_timedelta(df["scheduled_transit_days"], unit="D")

    df = df[[c for c in df.columns if c not in OUTCOMES] + OUTCOMES]
    return df


def validate(df: pd.DataFrame) -> None:
    today = pd.Timestamp.today().normalize()
    assert len(df) == C.N_ROWS, len(df)
    assert df["order_date"].max() < today, "future order dates remain"
    assert (df["ship_date"] >= df["order_date"]).all()
    assert df["shipment_id"].is_unique
    assert df.drop(columns=OUTCOMES).isna().sum().sum() == 0, "unexpected nulls"
    assert "supplyshield_risk_score" not in df
    assert df["dest_port_state"].notna().all()


def main():
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    df = fix()
    validate(df)
    df.to_csv(C.FIXED_FILE, index=False)
    print(f"fixed file -> {C.FIXED_FILE} rows={len(df)} late_rate={df.late_delivery.mean():.4f} "
          f"dates={df.order_date.min().date()}..{df.order_date.max().date()}")


if __name__ == "__main__":
    main()
