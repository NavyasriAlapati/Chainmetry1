# Chainmetry 4.0 — Predictive Supply-Chain Risk Intelligence

University of North Texas | DTSC 5082 | Fall 2026. Team capstone prototype.

## Start here

1. Extract this ZIP on your computer. Open `START_HERE_COLAB.ipynb` in Google Colab.
2. Run numbered steps 1–5. When prompted, upload the **unextracted `Chainmetry_4.0_Clean_Final_Submission.zip`**. Open the new dashboard URL. Step 6 (tests) and later Gemini evaluation steps are optional. No model retraining is needed.
3. To inspect EDA, open `Chainmetry_EDA.ipynb`; it includes executed outputs. To rerun, use the extracted project root and follow the notebook path instructions. CSV tables and charts are in `reports/eda/`.

## Local run

Use the original pinned Python 3.12 environment. From the `Chainmetry_4.0` directory:

```bash
python -m pip install -r requirements.txt
python verify_round4_release.py
python -m streamlit run dashboard/app.py
```

Optional checks: `python -m pytest -q`; `PYTHONPATH=src python -m chainmetry.verify` (PowerShell: `$env:PYTHONPATH = "$PWD/src"` then `python -m chainmetry.verify`). API: `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`. Dependency lock preserved from source; installation was not retested in this repackaging.

## Eight dashboard views

Overview; Shipment risk & actions; Model evidence; BTS port intelligence; Weather context; Data & method; AI alert assistant; Cost sensitivity.

Gemini is optional. In Colab, add `GEMINI_API_KEY` as a secret and enable notebook access. Locally set `CHAINMETRY_LLM_PROVIDER=gemini`, `GEMINI_API_KEY` securely, and `CHAINMETRY_GEMINI_MODEL` to an available compatible model (launcher default: `gemini-3.5-flash-lite`, availability not verified). No API key is needed for the deterministic assistant or cost sensitivity. Live generation requires explicit consent and submits approved synthetic evidence sentences; malformed responses or provider failure use the rule-based fallback. Never commit credentials or confidential shipment data. The Colab proxy configuration is for a demonstration, not secure public deployment.

Cost sensitivity uses saved test probabilities and labels, the fixed threshold of 0.29, and hypothetical missed-late/false-alert costs. It does not retrain or optimize the model. The alert-all comparator is unconstrained.

## Research evidence

- `data/`: original 50,000-record synthetic input, cleaned and model-ready 20,000-record datasets, BTS raw export and processed historical experiment data.
- `models/`, `src/`, `dashboard/`, `api/`, `chainmetry3/`: trained artifacts and current code, including historical experiment implementation.
- `reports/final/`: frozen results (1,552 diagnostic test shipments; ROC-AUC 0.68693; threshold 0.29), test predictions and original verification records.
- `reports/chainmetry3/`: separate historical BTS experiment (790 test shipments; CatBoost+BTS AUC 0.73036). Not a direct comparison with the serving model.
- `reports/eda/`: executed exploratory analysis including missingness, skewness and subgroup diagnostics.
- `reports/round4/`: cost sensitivity, archived tests and current package checksums. `reports/ai_evaluation_archived/`: saved prior AI evaluation, not a new live test.
- `tests/`: automated tests; `docs/` and `FINAL_HANDOVER.md`: historical research/development documentation. Earlier six-tab instructions in those files are superseded by this README.

## Interpretation and reproducibility

Synthetic outcomes, assumed operational timestamps and overlapping historical development dates limit generalization. The original dataset generator identity is unverified. Historical weather/GSCPI fields are simulated and excluded from the serving model; NWS alerts are separate context. Cost estimates are hypothetical, and scenario changes are not causal treatment effects. The assistant does not execute bookings or decisions. The archived Gemini evaluation reports 30 accepted of 30 attempts; this is not independent evidence of factual accuracy or planner preference. Check the original BTS export provenance and redistribution terms before public release. No new license grant is implied.

## Clean package changes

Removed identical launcher copies, redundant setup documents, duplicate BTS exports and superseded legacy code. Retained current dashboard, EDA, tests, all model artifacts and saved research reports. The historical `reports/final/build_manifest.json` describes an older build; use `verify_round4_release.py` for the current package. The existing full dependency lock and original model/data hashes are preserved. No new training or live Gemini experiment was performed.
