import boto3
import os

glue = boto3.client("glue")


def lambda_handler(event, context):
    job_name = os.environ.get("GLUE_JOB_NAME", "fraud-training-job")
    source_path = os.environ.get("SOURCE_PATH", "s3://fraud-dataset-bucket-hn/data/creditcard.csv")
    model_path = os.environ.get("MODEL_PATH", "s3://fraud-model-bucket-hn/model")

    response = glue.start_job_run(
        JobName=job_name,
        Arguments={
            "--SOURCE_PATH": source_path,
            "--MODEL_PATH": model_path
        }
    )

    return {
        "statusCode": 200,
        "body": f"Started retraining Glue job: {response['JobRunId']}"
    }
