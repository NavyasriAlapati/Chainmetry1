"""Step 4 - prescriptive layer: cheapest mitigation per at-risk shipment, under each receiver's budget.

For every alerted shipment we re-score counterfactuals with the model:
  * upgrade handling tier   Standard -> Expedited -> Express -> Priority
  * switch to the alternate route (if one exists)
net_benefit = (p_now - p_after) * COST_MISSED_LATE - action_cost
Then a greedy knapsack picks actions by benefit-per-dollar until each receiver's budget is used.
Counterfactual effects are MODEL estimates (associational), stated as such.
"""
import numpy as np
import pandas as pd

from . import config as C
from .model import ChainmetryModel

TIERS = ["Standard", "Expedited", "Express", "Priority"]
# relative cost of each tier vs Standard (median shipping cost by tier in the team data)
TIER_COST = {"Standard": 1.00, "Expedited": 1.043, "Express": 1.085, "Priority": 1.162}
HANDLING_FEE = 75.0  # fixed admin cost of any intervention


def candidate_actions(row: pd.Series) -> list[tuple[str, dict, float]]:
    acts = []
    cur = row["shipping_service"]
    for t in TIERS[TIERS.index(cur) + 1:] if cur in TIERS else []:
        cost = row["shipping_cost_usd"] * (TIER_COST[t] / TIER_COST[cur] - 1) + HANDLING_FEE
        acts.append((f"Upgrade to {t}", {"shipping_service": t}, cost))
    if row.get("alternate_route_available", 0) == 1 and row["alternate_route_transit_days"] > 0:
        cost = max(row["alternate_route_cost_usd"] - row["shipping_cost_usd"], 0) + HANDLING_FEE
        acts.append(("Switch to alternate route", {"scheduled_transit_days": row["alternate_route_transit_days"]}, cost))
    return acts


def recommend(model: ChainmetryModel, orders: pd.DataFrame) -> pd.DataFrame:
    orders = orders.reset_index(drop=True)
    # A shared receiver budget must not grow when rows disagree. Use the minimum.
    orders["receiver_budget_usd"] = orders.groupby("receiver_id")["receiver_budget_usd"].transform("min")
    p_now = model.proba(orders)
    rows = []
    for i, r in orders.iterrows():
        if p_now[i] < model.threshold:
            continue
        acts = candidate_actions(r)
        if not acts:
            continue
        cf = pd.DataFrame([{**r.to_dict(), **chg} for _, chg, _ in acts])
        p_after = model.proba(cf)
        for (name, _, cost), pa in zip(acts, p_after):
            benefit = (p_now[i] - pa) * C.COST_MISSED_LATE - cost
            rows.append({"shipment_id": r["shipment_id"], "receiver_id": r["receiver_id"],
                         "receiver_budget_usd": r["receiver_budget_usd"], "action": name,
                         "risk_now": round(p_now[i], 4), "risk_after": round(float(pa), 4),
                         "action_cost_usd": round(cost, 2), "net_benefit_usd": round(benefit, 2)})
    if not rows:
        return pd.DataFrame()
    cand = pd.DataFrame(rows)
    cand = cand[cand.net_benefit_usd > 0]
    best = cand.sort_values("net_benefit_usd", ascending=False).drop_duplicates("shipment_id")
    best["benefit_per_dollar"] = best.net_benefit_usd / best.action_cost_usd
    best = best.sort_values("benefit_per_dollar", ascending=False)
    spent, chosen = {}, []
    for _, r in best.iterrows():
        s = spent.get(r.receiver_id, 0.0)
        ok = s + r.action_cost_usd <= r.receiver_budget_usd
        chosen.append(ok)
        if ok:
            spent[r.receiver_id] = s + r.action_cost_usd
    best["selected_within_budget"] = chosen
    return best.reset_index(drop=True)


def summary(plan: pd.DataFrame) -> dict:
    if plan.empty:
        return {"actions": 0}
    sel = plan[plan.selected_within_budget]
    return {"candidates_with_positive_benefit": int(len(plan)), "selected": int(len(sel)),
            "spend_usd": round(float(sel.action_cost_usd.sum()), 2),
            "expected_net_benefit_usd": round(float(sel.net_benefit_usd.sum()), 2),
            "expected_late_shipments_avoided": round(float((sel.risk_now - sel.risk_after).sum()), 1),
            "action_mix": sel.action.value_counts().to_dict()}
