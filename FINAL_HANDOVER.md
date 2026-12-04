> Historical Chainmetry 3.1 record. For the current eight-tab version, follow README.md and START_HERE_COLAB.ipynb instead.

# Chainmetry 3.1 capstone handover

This is the integrated code submission built from your latest project files. Start with FINAL_RUN.ipynb. No replacement shipment data or outcome labels were generated.

## 1. Run in Google Colab

1. Extract Chainmetry_Final.zip into a NEW Google Drive folder named `Chainmetry_Final`. The resulting path should be `MyDrive/Chainmetry_Final/chainmetry`.
2. Upload/open `FINAL_RUN.ipynb` in Colab. Run its cells in order. It mounts Drive, locates the project, installs the locked environment, checks artifacts, runs tests, and opens the main dashboard in a new tab.
3. Keep the runtime connected. The dashboard has six tabs: Overview, Shipment risk & actions, Model evidence, BTS port intelligence, Weather context, Data & method.

The notebook does not regenerate data or retrain models by default. If the folder is not found, edit PROJECT in the location cell to your NEW extracted folder. Do not overwrite your existing Chainmetry_3 folder.

The temporary Colab launcher disables origin/XSRF protection to support Colab's proxy. Public deployment needs restricted origins and authentication. It is a demo launcher, not a deployment configuration.

## 2. What to demonstrate

- Overview: serving profile, record counts and locked threshold.
- Shipment risk & actions: filter historical test shipments, select an ID, inspect probability and SHAP reasons, and change the scenario budget. Download the scored rows. Run the distribution-drift check.
- Model evidence: compare final operations/baseline results, inspect chronological cohorts, then inspect the historical BTS challenger and its explanations.
- BTS port intelligence: select a port group and inspect the original historical count series and flagged source exception.
- Weather context: refresh NWS alerts. The snapshot has a UTC timestamp and source mode. Alerts do not alter the operations model. No alert is not evidence of safe weather.
- Data & method: show the synthetic/real distinction, assumed business costs and research limitations.

## 3. Results and their meaning

### Serving model: operations-only diagnostic evaluation

The final serving model is calibrated XGBoost using shipment attributes, operational indicators and rolling delivery history. Its default feature set excludes retrospective weather and GSCPI because their historical availability at prediction time is unverified.

Test period: November–December 2024, 1,552 records.

| Metric | Operations model |
|---|---:|
| ROC-AUC | 0.68693 |
| Average precision | 0.51795 |
| Brier score | 0.19859 |
| Alert threshold | 0.290 |
| Precision | 52.89% |
| Recall | 46.58% |
| Alert rate | 28.99% |
| Simulated test cost | $357,800 |
| Best of alert-all/alert-none cost | $416,400 |
| Reduction versus that naive reference | 14.07% |

The naive alert-all policy exceeds the 40% policy-selection cap and is an unconstrained reference, not a feasible capacity-matched competitor. Costs assume $1,000 per missed late delivery and $400 per false alert. These figures are not realized savings. The cap is enforced on the policy cohort, not guaranteed for every future batch.

Training, tuning, calibration, policy selection and testing use separate date-defined cohorts with waiting periods. Every outcome must be available before the next fitted stage starts. The build fails if any cohort outcome is immature; it does not selectively drop late arrivals. The full data contain 20,000 records; 9,905 waiting-period records are not used as fitted cohorts. This reduces sample size and changes the protocol relative to the old results.

Operational feature availability is assumed in this synthetic dataset. The test dates overlap dates examined in earlier experiments, so this is a transparent diagnostic rerun, not a fresh independent operational validation. Rolling histories update with outcomes observable before each order while the trained model remains frozen.

### Original BTS challenger: historical experiment

The original CatBoost + BTS bundle reproduces ROC-AUC **0.7303646**, average precision **0.5255487**, threshold **0.38** and simulated test cost **$157,600** on 790 test records. The loaded model's probabilities match the saved file within floating-point precision.

All six saved BTS model/feature comparisons reconcile with their prediction files. Baseline XGBoost has the lowest simulated cost in that historical comparison ($149,800); CatBoost + BTS has the highest AUC. These are different objectives.

The BTS test covers only five observation weeks. Its CatBoost lift confidence interval crosses zero. The experiment retains retrospective/simulated weather inputs, uses synthetic outcomes and assumes a seven-day BTS publication delay. Do not describe 0.73036 as validated live-shipment accuracy or compare it directly with the serving model's AUC from a different period and protocol.

The original CatBoost pipeline uses scikit-learn 1.6.1 and was verified in an isolated compatible runtime. The final app uses an exported native CatBoost classifier plus the original one-hot schema, avoiding that old pickle's version dependency. Portable predictions match the original exactly to numerical precision.

## 4. Data provenance

- Original synthetic shipment data and labels remain byte-for-byte unchanged.
- Main model-ready file: 20,000 rows and 61 columns.
- BTS original validated export: 113 observations, July 2021–September 2023, one aggregate mismatch. Original source counts remain unchanged. Four-observation statistics are not necessarily four calendar weeks.
- BTS join: 8,297 fresh matches out of 20,000 shipments (41.485%). The publication lag is assumed, not verified source metadata.
- Historical weather and GSCPI in the uploaded model-ready file are marked OFFLINE_SIMULATED. Adapters for real sources are preserved but do not establish a real-data training run.
- NWS active alerts: real, current only after a successful network refresh. A successful snapshot for the ten project states is included. Refresh before presenting current conditions.

Twelve original data/model artifacts are tracked in `reports/final/input_manifest.json`. `python -m chainmetry.verify` checks their hashes, main inference, original BTS predictions and API requests.

## 5. Local run and API

Use Python 3.12 and a new virtual environment. From this directory:

```bash
python -m pip install -r requirements-locked.txt
python -m pytest -q
# macOS/Linux
PYTHONPATH=src python -m chainmetry.verify
python -m streamlit run dashboard/app.py
```

For PowerShell, set `$env:PYTHONPATH = "$PWD/src"`, then `python -m chainmetry.verify`.

In a separate terminal:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`. Use `reports/final/sample_request.json` for scoring/recommendation requests. `/health` reports the chosen model profile and required fields. `/score` and `/recommend` share inference/validation with Streamlit. Batches are bounded to 500 rows. Unknown categories and malformed/missing inputs return 422. A missing/incompatible model returns 503.

For API weather refresh, configure `CHAINMETRY_REFRESH_TOKEN` and send it in the `X-Refresh-Token` header. `NWS_CONTACT` can provide a contact email for NWS requests. Failed source fetches retain the prior weather snapshot and surface an error. Dashboard refresh is intended for a trusted local/Colab demo. Scores never trigger bookings or send messages.

## 6. Reproduce the final build

```bash
PYTHONPATH=src python -m chainmetry.finalize
PYTHONPATH=src python -m chainmetry.verify
```

Rebuilds use the existing CSV and labels. Output paths are `models/final` and `reports/final`; original models, data and experiment outputs stay intact. Dependencies are pinned in requirements-locked.txt. Exact bitwise reproduction across Python, platform and hardware remains environment-dependent.

The historical three-algorithm benchmark is preserved in `chainmetry3/benchmark.py`; default training still has the old validation protocol. The main final notebook deliberately does not rerun that historical benchmark. Legacy data-generation routines and old notebook instructions are reference material under legacy and the existing source modules.

## 7. Submission and claim boundaries

Code package: this folder including FINAL_RUN.ipynb, source, model artifacts, reports, tests, requirements and documentation. GitHub checks are configured but have not run on a remote repository here. No repository or site was published.

This completes the integrated capstone prototype within its stated synthetic-data scope. It does not establish production readiness, commercial superiority, causal intervention effects, or accuracy on real delivery outcomes. Those are research/deployment limitations to disclose, not missing prototype features.

Before submission, run the final notebook in YOUR Colab session and open the main dashboard. The grading rubric, paper, presentation and team-member contributions need to agree with the exact experiment quoted. AI assisted code review, debugging and documentation; the team remains responsible for verification and any required course disclosure.
