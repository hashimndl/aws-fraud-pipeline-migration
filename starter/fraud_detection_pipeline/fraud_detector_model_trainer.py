import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from awsglue.dynamicframe import DynamicFrame
from pyspark.sql.functions import col, when
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml import Pipeline


def get_arg(args, name, default=None):
    return args[name] if name in args else default


# Accept the required Udacity/AWS Glue style arguments.
# Example:
# --SOURCE_PATH s3://fraud-dataset-bucket-hn/data/creditcard.csv
# --MODEL_PATH  s3://fraud-model-bucket-hn/model
required = ["JOB_NAME"]
optional = ["SOURCE_PATH", "MODEL_PATH", "DATA_BUCKET", "MODEL_BUCKET"]
present = [a.replace("--", "") for a in sys.argv if a.startswith("--")]
resolved_names = required + [name for name in optional if name in present]
args = getResolvedOptions(sys.argv, resolved_names)

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
logger = glueContext.get_logger()

job = Job(glueContext)
job.init(args["JOB_NAME"], args)

source_path = get_arg(args, "SOURCE_PATH")
model_path = get_arg(args, "MODEL_PATH")

# Backward-compatible bucket parameters used in the AWS screenshots.
if not source_path:
    data_bucket = get_arg(args, "DATA_BUCKET", "fraud-dataset-bucket-hn")
    source_path = f"s3://{data_bucket}/data/creditcard.csv"

if not model_path:
    model_bucket = get_arg(args, "MODEL_BUCKET", "fraud-model-bucket-hn")
    model_path = f"s3://{model_bucket}/model"

logger.info(f"Reading training data from: {source_path}")
logger.info(f"Saving trained Spark ML model to: {model_path}")

# Read from S3 using AWS Glue DynamicFrame, not pandas/local files.
dynamic_frame = glueContext.create_dynamic_frame.from_options(
    connection_type="s3",
    connection_options={"paths": [source_path]},
    format="csv",
    format_options={"withHeader": True, "separator": ","}
)

df = dynamic_frame.toDF()

# Credit card dataset columns: Time, V1-V28, Amount, Class.
label_col = "Class"
feature_cols = [c for c in df.columns if c != label_col]

# Cast all input features and label to DoubleType for Spark ML.
for c in feature_cols + [label_col]:
    df = df.withColumn(c, col(c).cast(DoubleType()))

# Drop rows with nulls after casting.
df = df.na.drop(subset=feature_cols + [label_col])

# Handle class imbalance with a weight column.
class_counts = df.groupBy(label_col).count().collect()
total_count = sum(row["count"] for row in class_counts)
weight_map = {float(row[label_col]): float(total_count) / float(row["count"]) for row in class_counts}

weight_for_0 = weight_map.get(0.0, 1.0)
weight_for_1 = weight_map.get(1.0, 1.0)

df = df.withColumn(
    "weight",
    when(col(label_col) == 0.0, weight_for_0).otherwise(weight_for_1)
)

train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="numericFeatures",
    handleInvalid="skip"
)

scaler = StandardScaler(
    inputCol="numericFeatures",
    outputCol="scaledFeatures",
    withStd=True,
    withMean=True
)

final_assembler = VectorAssembler(
    inputCols=["scaledFeatures"],
    outputCol="features"
)

rf = RandomForestClassifier(
    labelCol=label_col,
    featuresCol="features",
    weightCol="weight",
    numTrees=50,
    maxDepth=8,
    seed=42
)

pipeline = Pipeline(stages=[assembler, scaler, final_assembler, rf])

logger.info("Training Spark ML pipeline model...")
model = pipeline.fit(train_df)

logger.info("Evaluating model on test dataset...")
predictions = model.transform(test_df)
predictions.select("prediction", label_col).show(10)

logger.info("Writing Spark ML PipelineModel to S3...")
model.write().overwrite().save(model_path)

# Also write transformed sample output as project evidence of processing.
output_path = model_path.rstrip("/") + "_sample_predictions"
predictions.select("prediction", label_col).write.mode("overwrite").parquet(output_path)

logger.info("Model training completed and saved to S3.")
job.commit()
