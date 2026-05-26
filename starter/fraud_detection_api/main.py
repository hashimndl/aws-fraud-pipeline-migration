import os
import boto3
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

app = FastAPI(title="Fraud Detection API")

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_PATH = os.getenv("MODEL_PATH", "s3://fraud-model-bucket-hn/model")
TEMP_S3_PATH = os.getenv("TEMP_S3_PATH", "s3://fraud-model-bucket-hn/tmp/")


class InputData(BaseModel):
    # Expected order:
    # Time, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10,
    # V11, V12, V13, V14, V15, V16, V17, V18, V19, V20,
    # V21, V22, V23, V24, V25, V26, V27, V28, Amount
    features: list[float]


feature_columns = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18",
    "V19", "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27",
    "V28", "Amount"
]

spark = (
    SparkSession.builder
    .appName("FraudDetectionAPI")
    .config("spark.hadoop.fs.s3a.endpoint", f"s3.{AWS_REGION}.amazonaws.com")
    .config("spark.hadoop.fs.s3a.aws.credentials.provider", "com.amazonaws.auth.DefaultAWSCredentialsProviderChain")
    .config("spark.sql.execution.arrow.pyspark.enabled", "false")
    .getOrCreate()
)

# boto3 is used to validate the S3 model location before Spark loads it.
s3_client = boto3.client("s3", region_name=AWS_REGION)

model = None


def parse_s3_uri(uri: str):
    if not uri.startswith("s3://"):
        raise ValueError("MODEL_PATH must start with s3://")
    no_scheme = uri.replace("s3://", "", 1)
    bucket, _, key = no_scheme.partition("/")
    return bucket, key.rstrip("/") + "/"


@app.on_event("startup")
async def load_model():
    global model

    try:
        bucket, prefix = parse_s3_uri(MODEL_PATH)
        s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1)
        model = PipelineModel.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(f"Unable to load Spark ML model from {MODEL_PATH}: {exc}") from exc


@app.get("/")
def root():
    return {"status": "running", "model_path": MODEL_PATH}


@app.get("/health")
def health():
    return {"health": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(data: InputData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    if len(data.features) != len(feature_columns):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(feature_columns)} features, received {len(data.features)}"
        )

    input_df = spark.createDataFrame([data.features], feature_columns)
    prediction_df = model.transform(input_df)
    prediction = prediction_df.select("prediction").collect()[0][0]

    return {
        "prediction": int(prediction),
        "label": "fraud" if int(prediction) == 1 else "not_fraud"
    }
