# labellag

**Know your model's accuracy before the labels show up.**

Most teams find out their model got worse a month late. The labels land, someone runs a report, and by then the damage is done.

Drift alarms don't fix that. They tell you the data changed. They don't tell you whether accuracy dropped, and those are not the same thing. In our taxi backtest the drift alarm stayed red for 20 months while accuracy sat within a few points of normal.

labellag estimates the accuracy number itself, from unlabeled traffic. When COVID hit, it caught the drop 46 days before the labels did.

![Estimated vs. actual accuracy](results/accuracy_vs_estimates.png)

Read the story: [Part 1, Drift alarms aren't accuracy alarms](https://medium.com/@saikumar98125/drift-alarms-arent-accuracy-alarms-9a3d1adc6eb3) and [Part 2, A SageMaker Model Monitor replacement for under a cent a run](https://medium.com/@saikumar98125/a-sagemaker-model-monitor-replacement-for-under-a-cent-a-run-6c03c800cec0).

## The test: 30 months of real traffic, COVID included

We trained a model to predict whether a NYC green-taxi ride tips at least 20%. Trained on January to March 2019, then left alone until December 2021. Every month the estimators saw only the features and the model's scores. The labels were used afterwards, to grade them.

Error against the real monthly accuracy, in percentage points. Lower is better.

| Period | No monitoring | CBPE | ATC | Importance weighting |
|---|---|---|---|---|
| All 30 months | 4.0 | 1.4 | 1.8 | **1.3** |
| Before COVID (Jul 2019 to Feb 2020) | 2.8 | 0.6 | **0.6** | 1.4 |
| COVID shock (Mar to Jun 2020) | 6.6 | 3.8 | **0.9** | 2.9 |
| Recovery (Jul 2020 to Dec 2021) | 4.0 | 1.2 | 2.5 | **0.9** |

Any estimator beats guessing. Over the full run, each one cut the error by 2 to 3 times.

Each one also has a specialty. ATC nailed the collapse: in April 2020 it said 68.0%, the truth was 67.8%. Importance weighting tracked the long recovery within about a point. For slow, quiet drift, CBPE and ATC were sharpest at 0.6 points.

And drift alarms? The drift score jumped to 0.88 in April 2020 and never came back below 0.72. Page on drift and you get paged for 20 months straight.

Monthly numbers: [`results/backtest_nyc_green_taxi.csv`](results/backtest_nyc_green_taxi.csv).

## 46 days ahead of the labels

Run it weekly and it gets better. ATC dropped below a 70% accuracy line in the week ending **15 March 2020**. It said 69.3%; the truth that week was 69.0%.

Now the labelled view. If labels land 30 days after the month closes, the first report showing accuracy under 70% arrives on 30 April. That's **46 days later**. Importance weighting raised the same flag 32 days early.

`python experiments/lead_time.py` reproduces it. Weekly numbers: [`results/lead_time_weekly.csv`](results/lead_time_weekly.csv).

## Same result, nine different ways

One dataset proves little, so we kept going. Two taxi fleets with different riders (green cabs in the outer boroughs, yellow cabs in Manhattan and at the airports), three model families, and a 3-class task: 210 model-months.

| Setting | No monitoring | CBPE | ATC | Importance weighting |
|---|---|---|---|---|
| Green, gradient boosting | 4.0 | 1.4 | 1.8 | **1.3** |
| Green, logistic regression | 1.2 | 1.5 | 2.7 | **0.6** |
| Green, random forest | 3.5 | 3.0 | 1.6 | **1.5** |
| Yellow, gradient boosting | 0.9 | **0.8** | 1.2 | 0.9 |
| Yellow, logistic regression | 1.4 | **1.1** | 5.6 | 1.1 |
| Yellow, random forest | 1.0 | **0.8** | 1.4 | 1.0 |
| Green, 3-class tip bucket | 7.8 | 5.0 | **4.1** | 5.1 |

Then we left taxis behind: hourly bike-sharing demand in Washington DC and half-hourly electricity prices in New South Wales. Importance weighting beat "no monitoring" there too, 3.5 vs 3.7 and 6.4 vs 6.5 points.

That's **9 settings across 3 domains, and importance weighting won against doing nothing in every one.** Use it as the default. Add ATC when you care about catching shocks fast.

`python experiments/robustness.py` and `python experiments/domains.py` reproduce it. Per-period numbers: [`results/robustness_summary.csv`](results/robustness_summary.csv).

## How each estimator works

| Estimator | The idea |
|---|---|
| `ConstantBaseline` | Assume accuracy never changes. This is what "no monitoring" means. |
| `CBPE` | Calibrate the model's confidence on a labelled window, then average it on new traffic. |
| `ATC` | Learn the confidence line that matches past accuracy, then count how many new predictions clear it ([Garg et al., ICLR 2022](https://arxiv.org/abs/2201.04234)). |
| `ImportanceWeighting` | Learn how new traffic differs from the labelled window, then re-weight the old labels to match. |

Works for binary and multiclass models. Drift scores (PSI and a domain classifier) come along for comparison.

## Try it

```bash
python -m venv .venv && .venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e ".[dev,experiments]"
pytest
```

```python
from labellag import ImportanceWeighting

est = ImportanceWeighting().fit(X_ref, y_ref, proba_ref)   # a labelled window
est.estimate(X_live, proba_live)                           # this week's traffic, no labels
```

The taxi backtest downloads about 150 MB of public NYC data and runs on a laptop in a few minutes:

```bash
python experiments/nyc_green_taxi/run_backtest.py
python experiments/nyc_green_taxi/plot_results.py
```

## Run it on AWS for under a cent

AWS has [closed SageMaker Model Monitor to new customers](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-availability-change.html). New accounts need another way to watch their models. Here's one: a SageMaker Pipeline that **retrains only when the estimated accuracy drops**.

```
deploy.py execute  (on demand; optional monthly EventBridge schedule via deploy.py schedule)
  -> SageMaker Pipeline "labellag-monitor"
       1. EstimateAccuracy        Processing, ml.t3.medium: this month's unlabeled traffic -> estimates + CloudWatch metrics
       2. AccuracyBelowThreshold  is the estimate under the line? (parameter, default 0.725)
            if yes -> 3. Retrain        Training, ml.m5.large, on the latest labelled months
                      4. RegisterModel  Model Registry, waits for a human to approve
  CloudWatch alarm on labellag/EstimatedAccuracy -> SNS
```

No custom containers. No endpoint, no notebook, nothing left running between runs.

```bash
pip install boto3 "botocore[crt]"
python aws/prepare_inputs.py
cd aws
python deploy.py up && python deploy.py pipeline
python deploy.py execute     # runs once and prints each step's time and cost
python deploy.py cost        # totals every job so far
python deploy.py down        # removes everything
```

| Run | Time | Cost |
|---|---|---|
| EstimateAccuracy (`ml.t3.medium`) | 134 s | $0.0019 |
| Retrain (`ml.m5.large`, only when the estimate drops) | 114 s | $0.0036 |
| Backfill of all 30 months (`ml.t3.medium`) | 513 s | $0.0071 |

On December 2021 the estimate came in at 71.4%, under the 72.5% line. The pipeline retrained on the latest labelled months, the new model scored 73.8% on held-out recent labels, and it went into the Model Registry waiting for approval.

Data: [NYC Taxi & Limousine Commission trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), UCI Bike Sharing, Elec2. License: MIT.
