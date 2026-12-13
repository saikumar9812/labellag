from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/opt/ml/processing/code")

import boto3  # noqa: E402
import pandas as pd  # noqa: E402

from labellag import ATC, CBPE, ConstantBaseline, ImportanceWeighting  # noqa: E402
from labellag.drift import domain_classifier_auc  # noqa: E402

INPUT = Path(os.environ.get("LABELLAG_INPUT", "/opt/ml/processing/input"))
OUTPUT = Path(os.environ.get("LABELLAG_OUTPUT", "/opt/ml/processing/output"))
NAMESPACE = "labellag"
MODEL_NAME = os.environ.get("MODEL_NAME", "nyc-green-tip")


def main() -> None:
    ref = pd.read_csv(INPUT / "reference" / "reference.csv.gz")
    features = [c for c in ref.columns if c not in ("label", "proba")]
    X_ref, y_ref, p_ref = ref[features].to_numpy(), ref["label"].to_numpy(), ref["proba"].to_numpy()
    estimators = [ConstantBaseline(), CBPE(), ATC(), ImportanceWeighting(random_state=0)]
    for est in estimators:
        est.fit(X_ref, y_ref, p_ref)

    results = []
    for path in sorted((INPUT / "production").glob("*.csv.gz")):
        cur = pd.read_csv(path)
        X, p = cur[features].to_numpy(), cur["proba"].to_numpy()
        row = {"month": path.name.split(".")[0], "n": int(len(cur))}
        row.update({est.name: round(est.estimate(X, p), 4) for est in estimators})
        row["domain_auc"] = round(domain_classifier_auc(X_ref, X, random_state=0), 4)
        results.append(row)
        print(json.dumps(row), flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "estimates.json").write_text(json.dumps(results, indent=2))
    (OUTPUT / "summary.json").write_text(json.dumps({"latest": results[-1]}))

    latest = results[-1]
    if os.environ.get("LABELLAG_PUBLISH", "1") == "0":
        return
    metrics = [
        {
            "MetricName": "EstimatedAccuracy",
            "Dimensions": [{"Name": "Model", "Value": MODEL_NAME}, {"Name": "Estimator", "Value": name}],
            "Value": latest[name],
            "Unit": "None",
        }
        for name in ("cbpe", "atc", "importance")
    ]
    metrics.append(
        {
            "MetricName": "DriftDomainAUC",
            "Dimensions": [{"Name": "Model", "Value": MODEL_NAME}],
            "Value": latest["domain_auc"],
            "Unit": "None",
        }
    )
    boto3.client("cloudwatch", region_name=os.environ.get("AWS_REGION", "us-east-1")).put_metric_data(
        Namespace=NAMESPACE, MetricData=metrics
    )
    print(f"published latest month {latest['month']} to CloudWatch namespace {NAMESPACE}", flush=True)


if __name__ == "__main__":
    main()
