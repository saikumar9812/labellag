# labellag

Estimate a production model's accuracy **before the labels arrive**.

Ground truth often shows up weeks or months after a prediction (tips, chargebacks, churn, returns). Until then, drift alarms tell you *that* the inputs changed, not *whether accuracy dropped*. `labellag` estimates the accuracy itself from unlabeled production traffic, and backtests each method against what the labels later revealed.

![Estimated vs. actual accuracy](results/accuracy_vs_estimates.png)

Write-up: [Drift alarms aren't accuracy alarms](https://medium.com/@saikumar98125/drift-alarms-arent-accuracy-alarms-9a3d1adc6eb3) (Medium).

## Results: 30 months of real drift, including COVID-19

A gradient-boosted classifier predicts whether a NYC green-taxi card payment tips at least 20%. It is trained on Jan–Mar 2019, calibrated on Apr–Jun 2019, then left alone from Jul 2019 to Dec 2021. Each month, the estimators see only that month's features and model scores; the labels are used afterwards to grade them.

Mean absolute error vs. actual monthly accuracy, in percentage points (lower is better):

| Period | No monitoring | CBPE | ATC | Importance weighting |
|---|---|---|---|---|
| All 30 months | 4.0 | 1.4 | 1.8 | **1.3** |
| Pre-COVID (Jul 2019 – Feb 2020) | 2.8 | 0.6 | **0.6** | 1.4 |
| COVID shock (Mar – Jun 2020) | 6.6 | 3.8 | **0.9** | 2.9 |
| Recovery (Jul 2020 – Dec 2021) | 4.0 | 1.2 | 2.5 | **0.9** |

What the backtest shows:

- **Every label-free estimator beats doing nothing by 2-3x** over the full period.
- **No single method wins every regime.** ATC tracked the COVID collapse almost exactly (April 2020: estimated 68.0%, actual 67.8%) but stayed 1-4 points too pessimistic through the recovery. CBPE and importance weighting were best during slow drift but under-reacted to the shock, when tipping behaviour itself changed and calibration no longer held.
- **Drift alarms are not accuracy alarms.** The domain-classifier AUC jumped to 0.88 in April 2020 and stayed above 0.72 through 2021, while accuracy was back within a few points of its reference. A team paging on drift would have been paged for 20 months.

Full monthly numbers: [`results/backtest_nyc_green_taxi.csv`](results/backtest_nyc_green_taxi.csv).

## Methods

| Estimator | Idea | Assumption |
|---|---|---|
| `ConstantBaseline` | Accuracy never changes (no monitoring) | Nothing ever shifts |
| `CBPE` | Expected accuracy from calibrated confidence | Calibration holds under covariate shift |
| `ATC` | Share of predictions above a confidence threshold learned on reference data ([Garg et al., ICLR 2022](https://arxiv.org/abs/2201.04234)) | Confidence ordering is stable |
| `ImportanceWeighting` | Reweight labelled reference rows by a density ratio from a domain classifier | Covariate shift with overlapping support |

Drift signals for comparison: per-feature PSI and a domain-classifier AUC. The unit tests check each estimator on synthetic covariate shift where the true accuracy is known.

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e ".[dev,experiments]"
pytest
```

```python
from labellag import CBPE

est = CBPE().fit(X_ref, y_ref, proba_ref)   # labelled reference window
est.estimate(X_prod, proba_prod)           # unlabeled production window -> estimated accuracy
```

Reproduce the backtest (downloads ~150 MB of public NYC TLC data on first run, CPU only, a few minutes):

```bash
python experiments/nyc_green_taxi/run_backtest.py
python experiments/nyc_green_taxi/plot_results.py
```

## On AWS: a pennies-per-month replacement for Model Monitor

SageMaker Model Monitor is [no longer open to new customers](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-availability-change.html). `aws/` runs `labellag` as a plain SageMaker Processing job instead:

- `aws/prepare_inputs.py` writes the labelled reference window and each production month **without labels** (features + model score only).
- `aws/job/monitor.py` runs in the stock scikit-learn container on `ml.t3.medium` ($0.05/hour), writes `estimates.json`, and publishes `labellag/EstimatedAccuracy` (per estimator) and `labellag/DriftDomainAUC` to CloudWatch.
- `aws/deploy.py up` creates a private S3 bucket (30-day expiry), a least-privilege IAM role, an SNS topic and a CloudWatch alarm on estimated accuracy. `run` starts one job and prints its cost; `down` deletes everything.

```bash
pip install boto3 "botocore[crt]"
python aws/prepare_inputs.py
python aws/deploy.py up
python aws/deploy.py run
python aws/deploy.py down
```

Nothing stays running between jobs: no endpoint, no notebook, no monitoring schedule.

## Roadmap

- EventBridge Scheduler trigger for the monthly job, and retraining only when *estimated accuracy* drops.
- Regime-aware ensemble (ATC for sudden shocks, importance weighting for slow drift).
- Regression support (direct loss estimation).

Data: [NYC Taxi & Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). License: MIT.
