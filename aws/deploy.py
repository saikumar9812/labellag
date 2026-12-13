from __future__ import annotations

import argparse
import json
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
PRICE_PER_HOUR = 0.05
ALARM_THRESHOLD = 0.70

session = boto3.Session(region_name=REGION)
account = session.client("sts").get_caller_identity()["Account"]
bucket = f"{NAME}-{account}-{REGION}"
role_name = f"{NAME}-processing-role"
s3, iam, sm = session.client("s3"), session.client("iam"), session.client("sagemaker")
cw, sns = session.client("cloudwatch"), session.client("sns")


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
                "Resource": f"arn:aws:logs:{REGION}:{account}:log-group:/aws/sagemaker/ProcessingJobs*",
            },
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
        LifecycleConfiguration={"Rules": [{"ID": "expire-30d", "Status": "Enabled", "Filter": {"Prefix": ""}, "Expiration": {"Days": 30}}]},
    )
    upload_dir(ROOT / "src" / "labellag", "code/labellag")
    upload_dir(ROOT / "aws" / "job", "code")
    upload_dir(INPUTS / "reference", "input/reference")
    upload_dir(INPUTS / "production", "input/production")

    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    try:
        iam.get_role(RoleName=role_name)
    except iam.exceptions.NoSuchEntityException:
        iam.create_role(RoleName=role_name, AssumeRolePolicyDocument=json.dumps(trust), Description="labellag SageMaker Processing job")
        iam.put_role_policy(RoleName=role_name, PolicyName=f"{NAME}-least-privilege", PolicyDocument=json.dumps(role_policy()))
        time.sleep(10)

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
    seconds = (desc["ProcessingEndTime"] - desc["ProcessingStartTime"]).total_seconds() if desc.get("ProcessingStartTime") else 0
    print(f"{job}: {status} in {seconds:.0f}s -> about ${seconds / 3600 * PRICE_PER_HOUR:.4f} on {INSTANCE}")
    if status != "Completed":
        print(desc.get("FailureReason", ""))
        return
    out = ROOT / "results" / "aws_estimates.json"
    s3.download_file(bucket, f"output/{job}/estimates.json", str(out))
    print(f"downloaded {out}")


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
    parser.add_argument("command", choices=["up", "run", "down"])
    {"up": up, "run": run, "down": down}[parser.parse_args().command]()
