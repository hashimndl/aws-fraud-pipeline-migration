# Migrating a Credit Card Fraud Pipeline to AWS

This repository contains the corrected AWS migration project files.

## Important Resubmission Fix

The reviewer requested that the training and API code use AWS-accessible S3 locations and Spark/Glue rather than pandas/local paths.

This version fixes that:

- `fraud_detector_model_trainer.py`
  - imports AWS Glue and PySpark libraries
  - reads the dataset from S3 using a Glue DynamicFrame
  - trains a Spark ML `RandomForestClassifier`
  - saves a Spark ML `PipelineModel` to S3

- `fraud_detection_api/main.py`
  - uses `boto3`
  - initializes a Spark session
  - loads the Spark ML model from S3 using `PipelineModel.load`
  - exposes `/health` and `/predict`

- `refresh_function.py`
  - uses `boto3`
  - starts the Glue training job
  - passes S3 source/model paths to Glue

## AWS Services

- Amazon S3: raw data and trained model storage
- AWS Glue: PySpark ETL and model training
- AWS Lambda: retraining workflow and/or API endpoint
- Amazon ECR: API container image storage
- Amazon CloudWatch: logging and monitoring

## Example Glue Job Parameters

```text
--SOURCE_PATH=s3://fraud-dataset-bucket-hn/data/creditcard.csv
--MODEL_PATH=s3://fraud-model-bucket-hn/model
```

The code also supports the earlier bucket-style arguments:

```text
--DATA_BUCKET=fraud-dataset-bucket-hn
--MODEL_BUCKET=fraud-model-bucket-hn
```

## API Environment Variables

```text
MODEL_PATH=s3://fraud-model-bucket-hn/model
TEMP_S3_PATH=s3://fraud-model-bucket-hn/tmp/
AWS_REGION=us-east-1
```
