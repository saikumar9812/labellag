from __future__ import annotations

import json
import time

from botocore.exceptions import ClientError

import deploy as d

PIPELINE = f"{d.NAME}-monitor"
GROUP = f"{d.NAME}-nyc-green-tip"
SCHEDULE = f"{d.NAME}-monthly"
SCHEDULER_ROLE = f"{d.NAME}-scheduler-role"
TRAIN_INSTANCE = "ml.m5.large"
scheduler = d.session.client("scheduler")


def _s3_input(name: str, prefix: str, dest: str) -> dict:
    return {"InputName": name, "S3Input": {"S3Uri": f"s3://{d.bucket}/{prefix}", "LocalPath": dest, "S3DataType": "S3Prefix", "S3InputMode": "File"}}


def definition(role_arn: str) -> dict:
    estimate = {
        "Name": "EstimateAccuracy",
        "Type": "Processing",
        "Arguments": {
            "RoleArn": role_arn,
            "AppSpecification": {"ImageUri": d.IMAGE, "ContainerEntrypoint": ["python3", "/opt/ml/processing/code/monitor.py"]},
            "ProcessingResources": {"ClusterConfig": {"InstanceCount": 1, "InstanceType": d.INSTANCE, "VolumeSizeInGB": 5}},
            "StoppingCondition": {"MaxRuntimeInSeconds": 900},
            "ProcessingInputs": [
                _s3_input("code", "code", "/opt/ml/processing/code"),
                _s3_input("reference", "input/reference", "/opt/ml/processing/input/reference"),
                _s3_input("production", "input/latest", "/opt/ml/processing/input/production"),
            ],
            "ProcessingOutputConfig": {"Outputs": [{"OutputName": "estimates", "S3Output": {"S3Uri": f"s3://{d.bucket}/pipeline-output/estimates", "LocalPath": "/opt/ml/processing/output", "S3UploadMode": "EndOfJob"}}]},
            "Environment": {"AWS_REGION": d.REGION, "MODEL_NAME": "nyc-green-tip"},
        },
        "PropertyFiles": [{"PropertyFileName": "Estimates", "OutputName": "estimates", "FilePath": "summary.json"}],
    }
    retrain = {
        "Name": "Retrain",
        "Type": "Training",
        "Arguments": {
            "RoleArn": role_arn,
            "AlgorithmSpecification": {"TrainingImage": d.IMAGE, "TrainingInputMode": "File"},
            "HyperParameters": {
                "sagemaker_program": json.dumps("train.py"),
                "sagemaker_submit_directory": json.dumps(f"s3://{d.bucket}/code/train/sourcedir.tar.gz"),
                "sagemaker_region": json.dumps(d.REGION),
            },
            "InputDataConfig": [{"ChannelName": "train", "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{d.bucket}/input/retrain", "S3DataDistributionType": "FullyReplicated"}}}],
            "OutputDataConfig": {"S3OutputPath": f"s3://{d.bucket}/models"},
            "ResourceConfig": {"InstanceCount": 1, "InstanceType": TRAIN_INSTANCE, "VolumeSizeInGB": 5},
            "StoppingCondition": {"MaxRuntimeInSeconds": 900},
        },
    }
    register = {
        "Name": "RegisterModel",
        "Type": "RegisterModel",
        "Arguments": {
            "ModelPackageGroupName": GROUP,
            "ModelPackageDescription": "Retrained because label-free estimated accuracy fell below the threshold",
            "ModelApprovalStatus": "PendingManualApproval",
            "InferenceSpecification": {
                "Containers": [{"Image": d.IMAGE, "ModelDataUrl": {"Get": "Steps.Retrain.ModelArtifacts.S3ModelArtifacts"}}],
                "SupportedContentTypes": ["text/csv"],
                "SupportedResponseMIMETypes": ["text/csv"],
            },
        },
    }
    gate = {
        "Name": "AccuracyBelowThreshold",
        "Type": "Condition",
        "Arguments": {
            "Conditions": [
                {
                    "Type": "LessThan",
                    "LeftValue": {"Std:JsonGet": {"PropertyFile": {"Get": "Steps.EstimateAccuracy.PropertyFiles.Estimates"}, "Path": "latest.importance"}},
                    "RightValue": {"Get": "Parameters.AccuracyThreshold"},
                }
            ],
            "IfSteps": [retrain, register],
            "ElseSteps": [],
        },
    }
    return {
        "Version": "2020-12-01",
        "Parameters": [{"Name": "AccuracyThreshold", "Type": "Float", "DefaultValue": 0.725}],
        "Steps": [estimate, gate],
    }


def upsert() -> None:
    role_arn = d.iam.get_role(RoleName=d.role_name)["Role"]["Arn"]
    try:
        d.sm.create_model_package_group(ModelPackageGroupName=GROUP, ModelPackageGroupDescription="NYC green-taxi tip model, retrained by labellag")
    except ClientError as e:
        if "already exists" not in str(e):
            raise
    body = json.dumps(definition(role_arn))
    try:
        d.sm.create_pipeline(PipelineName=PIPELINE, PipelineDefinition=body, RoleArn=role_arn, PipelineDescription="Label-free accuracy monitor that retrains only when estimated accuracy drops")
    except ClientError as e:
        if "already exists" not in str(e):
            raise
        d.sm.update_pipeline(PipelineName=PIPELINE, PipelineDefinition=body, RoleArn=role_arn)
    print(f"pipeline {PIPELINE} and model package group {GROUP}; runs only when you call execute (or add a schedule with: deploy.py schedule)")


def schedule() -> None:
    _schedule(d.sm.describe_pipeline(PipelineName=PIPELINE)["PipelineArn"])
    print(f"schedule {SCHEDULE} created DISABLED (1st of each month, 06:00 UTC); enable it in EventBridge Scheduler when going live")


def _schedule(pipeline_arn: str) -> None:
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "scheduler.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    try:
        role_arn = d.iam.get_role(RoleName=SCHEDULER_ROLE)["Role"]["Arn"]
    except d.iam.exceptions.NoSuchEntityException:
        role_arn = d.iam.create_role(RoleName=SCHEDULER_ROLE, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        d.iam.put_role_policy(RoleName=SCHEDULER_ROLE, PolicyName="start-pipeline", PolicyDocument=json.dumps({"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "sagemaker:StartPipelineExecution", "Resource": pipeline_arn}]}))
        time.sleep(10)
    target = {"Arn": "arn:aws:scheduler:::aws-sdk:sagemaker:startPipelineExecution", "RoleArn": role_arn, "Input": json.dumps({"PipelineName": PIPELINE, "ClientRequestToken": "<aws.scheduler.execution-id>"})}
    args = {"Name": SCHEDULE, "ScheduleExpression": "cron(0 6 1 * ? *)", "FlexibleTimeWindow": {"Mode": "OFF"}, "Target": target, "State": "DISABLED"}
    try:
        scheduler.create_schedule(**args)
    except scheduler.exceptions.ConflictException:
        scheduler.update_schedule(**args)


def execute() -> None:
    arn = d.sm.start_pipeline_execution(PipelineName=PIPELINE)["PipelineExecutionArn"]
    print(f"started {arn.split('/')[-1]}; waiting...", flush=True)
    while (status := d.sm.describe_pipeline_execution(PipelineExecutionArn=arn)["PipelineExecutionStatus"]) == "Executing":
        time.sleep(20)
    total = 0.0
    for step in reversed(d.sm.list_pipeline_execution_steps(PipelineExecutionArn=arn)["PipelineExecutionSteps"]):
        meta, detail = step.get("Metadata", {}), ""
        if "ProcessingJob" in meta:
            seconds, price, c = d.processing_cost(d.sm.describe_processing_job(ProcessingJobName=meta["ProcessingJob"]["Arn"].split("/")[-1]))
            total += c
            detail = f"<= {seconds:.0f}s x ${price}/h = ${c:.4f}"
        elif "TrainingJob" in meta:
            seconds, price, c = d.training_cost(d.sm.describe_training_job(TrainingJobName=meta["TrainingJob"]["Arn"].split("/")[-1]))
            total += c
            detail = f"billable {seconds:.0f}s x ${price}/h = ${c:.4f}"
        elif "Condition" in meta:
            detail = f"outcome={meta['Condition'].get('Outcome')}"
        elif "RegisterModel" in meta:
            detail = meta["RegisterModel"]["Arn"]
        print(f"  {step['StepName']:<24} {step['StepStatus']:<10} {detail} {step.get('FailureReason', '')}")
    print(f"pipeline {status}; compute cost at most ${total:.4f}")


def teardown() -> None:
    for fn in (lambda: scheduler.delete_schedule(Name=SCHEDULE), lambda: d.sm.delete_pipeline(PipelineName=PIPELINE)):
        try:
            fn()
        except ClientError:
            pass
    for pkg in d.sm.list_model_packages(ModelPackageGroupName=GROUP).get("ModelPackageSummaryList", []):
        d.sm.delete_model_package(ModelPackageName=pkg["ModelPackageArn"])
    try:
        d.sm.delete_model_package_group(ModelPackageGroupName=GROUP)
        d.iam.delete_role_policy(RoleName=SCHEDULER_ROLE, PolicyName="start-pipeline")
        d.iam.delete_role(RoleName=SCHEDULER_ROLE)
    except ClientError:
        pass
