import pandas as pd
import pytest

from chainmetry import config as C

pytestmark = pytest.mark.skipif(not (C.MODELS / "chainmetry_bundle.joblib").exists(), reason="train first")


def test_health_and_score():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    rows = pd.read_csv(C.REPORTS / "test_predictions.csv").head(3)
    payload = {"shipments": rows.where(rows.notna(), None).to_dict(orient="records")}
    out = c.post("/score", json=payload).json()
    assert len(out) == 3 and 0 <= out[0]["risk_probability"] <= 1 and out[0]["reasons"]
    rec = c.post("/recommend", json=payload)
    assert rec.status_code == 200
    bad = c.post("/score", json={"shipments": [{"quantity": 1}]})
    assert bad.status_code == 422
