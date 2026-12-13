from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "build" / "aws_inputs"
REGION = "us-east-1"
NAME = "labellag"
IMAGE = "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
INSTANCE = "ml.t3.medium"
ALARM_THRESHOLD = 0.70

session = boto3.Session(region_name=REGION)
account = session.client("sts").get_caller_identity()["Account"]
bucket = f"{NAME}-{account}-{REGION}"
role_name = f"{NAME}-processing-role"
s3, iam, sm = session.client("s3"), session.client("iam"), session.client("sagemaker")
cw, sns = session.client("cloudwatch"), session.client("sns")
_prices: dict = {}


def hourly_price(component: str, instance: str) -> float:
    if (component, instance) not in _prices:
        pricing = session.client("pricing", region_name="us-east-1")
        filters = [{"Type": "TERM_MATCH", "Field": f, "Value": v} for f, v in (("regionCode", REGION), ("instanceName", instance), ("component", component))]
        product = json.loads(pricing.get_products(ServiceCode="AmazonSageMaker", Filters=filters, MaxResults=1)["PriceList"][0])
        term = next(iter(product["terms"]["OnDemand"].values()))
        _prices[(component, instance)] = float(next(iter(term["priceDimensions"].values()))["pricePerUnit"]["USD"])
    return _prices[(component, instance)]


def processing_cost(desc: dict) -> tuple[float, float, float]:
    """Upper bound: creation to end (includes instance startup), so the bill can only be lower."""
    end = desc.get("ProcessingEndTime") or datetime.now(timezone.utc)
    seconds = (end - desc["CreationTime"]).total_seconds()
    cluster = desc["ProcessingResources"]["ClusterConfig"]
    price = hourly_price("Processing", cluster["InstanceType"]) * cluster["InstanceCount"]
    return seconds, price, seconds / 3600 * price


def training_cost(desc: dict) -> tuple[float, float, float]:
    seconds = float(desc.get("BillableTimeInSeconds") or 0)
    rc = desc["ResourceConfig"]
    price = hourly_price("Training", rc["InstanceType"]) * rc["InstanceCount"]
    return seconds, price, seconds / 3600 * price


def upload_dir(local: Path, prefix: str) -> None:
    for path in local.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            s3.upload_file(str(path), bucket, f"{prefix}/{path.relative_to(local).as_posix()}")


def role_policy() -> dict:
    return {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": f"arn:aws:s3:::{bucket}/*"},
            {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": f"arn:aws:s3:::{bucket}"},
            {
                "Effect": "Allow",
                "Action": "cloudwatch:PutMetricData",
                "Resource": "*",
                "Condition": {"StringEquals": {"cloudwatch:namespace": NAME}},
            },
            {
                "Effect": "Allow",
                "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
                "Resource": [f"arn:aws:logs:{REGION}:{account}:log-group:/aws/sagemaker/ProcessingJobs*", f"arn:aws:logs:{REGION}:{account}:log-group:/aws/sagemaker/TrainingJobs*"],
            },
            {
                "Effect": "Allow",
                "Action": ["sagemaker:CreateProcessingJob", "sagemaker:CreateTrainingJob", "sagemaker:CreateModelPackage", "sagemaker:CreateModelPackageGroup", "sagemaker:DescribeModelPackageGroup", "sagemaker:DescribeModelPackage", "sagemaker:ListModelPackages", "sagemaker:CreateModelPackageGroup", "sagemaker:DescribeModelPackageGroup", "sagemaker:DescribeProcessingJob", "sagemaker:DescribeTrainingJob", "sagemaker:StopProcessingJob", "sagemaker:StopTrainingJob", "sagemaker:AddTags", "sagemaker:ListTags"],
                "Resource": "*",
            },
            {"Effect": "Allow", "Action": "iam:PassRole", "Resource": f"arn:aws:iam::{account}:role/{role_name}", "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}},
            {
                "Effect": "Allow",
                "Action": ["ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
                "Resource": "*",
            },
        ],
    }


def up() -> None:
    try:
        s3.create_bucket(Bucket=bucket)
    except ClientError as e:
        if e.response["Error"]["Code"] != "BucketAlreadyOwnedByYou":
            raise
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={k: True for k in ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")},
    )
    s3.put_bucket_lifecycle_configuration(
        Bucket=bucket,
        LifecycleConfiguration={"Rules": [{"ID": f"expire-{prefix.strip('/')}-180d", "Status": "Enabled", "Filter": {"Prefix": prefix}, "Expiration": {"Days": 180}} for prefix in ("output/", "pipeline-output/")]},
    )
    upload_dir(ROOT / "src" / "labellag", "code/labellag")
    upload_dir(ROOT / "aws" / "job", "code")
    upload_dir(INPUTS / "reference", "input/reference")
    upload_dir(INPUTS / "production", "input/production")
    upload_dir(INPUTS / "retrain", "input/retrain")
    latest = sorted((INPUTS / "production").glob("*.csv.gz"))[-1]
    s3.upload_file(str(latest), bucket, f"input/latest/{latest.name}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(ROOT / "aws" / "job" / "train.py", arcname="train.py")
    s3.put_object(Bucket=bucket, Key="code/train/sourcedir.tar.gz", Body=buf.getvalue())

    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    try:
        iam.get_role(RoleName=role_name)
    except iam.exceptions.NoSuchEntityException:
        iam.create_role(RoleName=role_name, AssumeRolePolicyDocument=json.dumps(trust), Description="labellag SageMaker jobs and pipeline")
        time.sleep(10)
    try:
        iam.put_role_policy(RoleName=role_name, PolicyName=f"{NAME}-least-privilege", PolicyDocument=json.dumps(role_policy()))
    except ClientError as e:
        if e.response["Error"]["Code"] != "AccessDenied":
            raise
        print("kept existing role policy: updating it needs an admin")

    topic = sns.create_topic(Name=f"{NAME}-alerts")["TopicArn"]
    cw.put_metric_alarm(
        AlarmName=f"{NAME}-estimated-accuracy-low",
        AlarmDescription="Label-free estimated accuracy dropped below threshold",
        Namespace=NAME,
        MetricName="EstimatedAccuracy",
        Dimensions=[{"Name": "Model", "Value": "nyc-green-tip"}, {"Name": "Estimator", "Value": "importance"}],
        Statistic="Minimum",
        Period=86400,
        EvaluationPeriods=1,
        Threshold=ALARM_THRESHOLD,
        ComparisonOperator="LessThanThreshold",
        TreatMissingData="notBreaching",
        AlarmActions=[topic],
    )
    print(f"up: s3://{bucket}, role {role_name}, alarm {NAME}-estimated-accuracy-low -> {topic}")


def run() -> None:
    job = f"{NAME}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    role_arn = iam.get_role(RoleName=role_name)["Role"]["Arn"]

    def s3_input(name: str, prefix: str, dest: str) -> dict:
        return {
            "InputName": name,
            "S3Input": {"S3Uri": f"s3://{bucket}/{prefix}", "LocalPath": dest, "S3DataType": "S3Prefix", "S3InputMode": "File"},
        }

    sm.create_processing_job(
        ProcessingJobName=job,
        RoleArn=role_arn,
        AppSpecification={"ImageUri": IMAGE, "ContainerEntrypoint": ["python3", "/opt/ml/processing/code/monitor.py"]},
        ProcessingResources={"ClusterConfig": {"InstanceCount": 1, "InstanceType": INSTANCE, "VolumeSizeInGB": 5}},
        StoppingCondition={"MaxRuntimeInSeconds": 900},
        ProcessingInputs=[
            s3_input("code", "code", "/opt/ml/processing/code"),
            s3_input("reference", "input/reference", "/opt/ml/processing/input/reference"),
            s3_input("production", "input/production", "/opt/ml/processing/input/production"),
        ],
        ProcessingOutputConfig={
            "Outputs": [
                {
                    "OutputName": "estimates",
                    "S3Output": {"S3Uri": f"s3://{bucket}/output/{job}", "LocalPath": "/opt/ml/processing/output", "S3UploadMode": "EndOfJob"},
                }
            ]
        },
        Environment={"AWS_REGION": REGION, "MODEL_NAME": "nyc-green-tip"},
    )
    print(f"started {job}; waiting...", flush=True)
    sm.get_waiter("processing_job_completed_or_stopped").wait(ProcessingJobName=job, WaiterConfig={"Delay": 20, "MaxAttempts": 90})
    desc = sm.describe_processing_job(ProcessingJobName=job)
    status = desc["ProcessingJobStatus"]
    seconds, price, cost = processing_cost(desc)
    print(f"{job}: {status}; at most {seconds:.0f}s x ${price}/h = ${cost:.4f} on {INSTANCE}")
    if status != "Completed":
        print(desc.get("FailureReason", ""))
        return
    out = ROOT / "results" / "aws_estimates.json"
    s3.download_file(bucket, f"output/{job}/estimates.json", str(out))
    print(f"downloaded {out}")


def cost() -> None:
    role_arn = iam.get_role(RoleName=role_name)["Role"]["Arn"]
    total = 0.0
    for page in sm.get_paginator("list_processing_jobs").paginate():
        for j in page["ProcessingJobSummaries"]:
            desc = sm.describe_processing_job(ProcessingJobName=j["ProcessingJobName"])
            if desc.get("RoleArn") == role_arn:
                seconds, price, c = processing_cost(desc)
                total += c
                print(f"processing {j['ProcessingJobName'][:50]:<50} {desc['ProcessingJobStatus']:<10} <= {seconds:6.0f}s x ${price}/h = ${c:.4f}")
    for page in sm.get_paginator("list_training_jobs").paginate():
        for j in page["TrainingJobSummaries"]:
            desc = sm.describe_training_job(TrainingJobName=j["TrainingJobName"])
            if desc.get("RoleArn") == role_arn:
                seconds, price, c = training_cost(desc)
                total += c
                print(f"training   {j['TrainingJobName'][:50]:<50} {desc['TrainingJobStatus']:<10} billable {seconds:6.0f}s x ${price}/h = ${c:.4f}")
    size = sum(o["Size"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket) for o in page.get("Contents", []))
    storage = size / 1e9 * 0.023
    print(f"s3 storage {size / 1e6:.1f} MB -> ${storage:.5f}/month (S3 Standard $0.023/GB-month)")
    print(f"TOTAL compute so far (upper bound): ${total:.4f}; everything else is inside AWS always-free limits")


def down() -> None:
    cw.delete_alarms(AlarmNames=[f"{NAME}-estimated-accuracy-low"])
    for topic in sns.list_topics()["Topics"]:
        if topic["TopicArn"].endswith(f":{NAME}-alerts"):
            sns.delete_topic(TopicArn=topic["TopicArn"])
    try:
        iam.delete_role_policy(RoleName=role_name, PolicyName=f"{NAME}-least-privilege")
        iam.delete_role(RoleName=role_name)
    except iam.exceptions.NoSuchEntityException:
        pass
    except ClientError as e:
        if e.response["Error"]["Code"] != "AccessDenied":
            raise
        print(f"kept IAM role {role_name}: deleting roles needs an admin")
    try:
        bucket_res = session.resource("s3").Bucket(bucket)
        bucket_res.objects.all().delete()
        bucket_res.delete()
    except ClientError as e:
        if e.response["Error"]["Code"] != "NoSuchBucket":
            raise
    print("down: alarm, topic, role and bucket deleted (CloudWatch metrics expire on their own)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy, run or tear down the labellag SageMaker monitor")
    parser.add_argument("command", choices=["up", "run", "pipeline", "schedule", "execute", "cost", "down"])
    import pipeline as pl

    commands = {"up": up, "run": run, "cost": cost, "down": lambda: (pl.teardown(), down()), "pipeline": pl.upsert, "schedule": pl.schedule, "execute": pl.execute}
    commands[parser.parse_args().command]()
