import sys
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

# --- Configuration and Constants ---
KAFKA_BOOTSTRAP_SERVERS = "kafka:9093"
TRAINING_TOPIC = "training_transactions"
PREDICTION_TOPIC = "live_transactions"
MODEL_PATH = "/home/jovyan/work/app/model"

# PostgreSQL Connection Details
POSTGRES_URL = "jdbc:postgresql://postgres:5432/fraud_detection"
POSTGRES_TABLE = "fraudulent_transactions"
POSTGRES_PROPERTIES = {
    "user": "frauduser",
    "password": "fraudpassword",
    "driver": "org.postgresql.Driver"
}

# Define the schema for the incoming Kafka data (as strings)
SCHEMA = StructType([
    StructField("step", StringType(), True),
    StructField("type", StringType(), True),
    StructField("amount", StringType(), True),
    StructField("nameOrig", StringType(), True),
    StructField("oldbalanceOrg", StringType(), True),
    StructField("newbalanceOrig", StringType(), True),
    StructField("nameDest", StringType(), True),
    StructField("oldbalanceDest", StringType(), True),
    StructField("newbalanceDest", StringType(), True),
    StructField("isFraud", StringType(), True),
    StructField("isFlaggedFraud", StringType(), True)
])

# Define the schema for casting
CAST_SCHEMA = {
    "step": IntegerType(),
    "type": StringType(),
    "amount": DoubleType(),
    "nameOrig": StringType(),
    "oldbalanceOrg": DoubleType(),
    "newbalanceOrig": DoubleType(),
    "nameDest": StringType(),
    "oldbalanceDest": DoubleType(),
    "newbalanceDest": DoubleType(),
    "isFraud": IntegerType(),
    "isFlaggedFraud": IntegerType()
}


def create_spark_session():
    """Creates and returns a Spark Session with necessary packages."""
    return (SparkSession.builder
            .appName("FraudDetection")
            .master("local[*]")
            .config("spark.jars.packages", "org.postgresql:postgresql:42.5.0,org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0")
            .getOrCreate())

def create_ml_pipeline():
    """Defines the machine learning pipeline."""
    type_indexer = StringIndexer(inputCol="type", outputCol="typeIndex")
    type_encoder = OneHotEncoder(inputCol="typeIndex", outputCol="typeVec")
    feature_cols = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'typeVec']
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    rf = RandomForestClassifier(labelCol="isFraud", featuresCol="features", numTrees=20)
    pipeline = Pipeline(stages=[type_indexer, type_encoder, assembler, rf])
    return pipeline

def process_dataframe(df):
    """Casts all columns from string to their correct types."""
    processed_df = df
    for col_name, col_type in CAST_SCHEMA.items():
        if col_name in processed_df.columns:
            processed_df = processed_df.withColumn(col_name, col(col_name).cast(col_type))
    processed_df = processed_df.dropna(subset=['step', 'amount', 'isFraud', 'type'])
    return processed_df

def train_model(spark, df):
    """Trains the model and saves it to disk."""
    print("Starting model training...")
    df_processed = process_dataframe(df)
    
    pipeline = create_ml_pipeline()
    model = pipeline.fit(df_processed)
    
    print(f"Saving model to {MODEL_PATH}...")
    model.write().overwrite().save(MODEL_PATH)
    print("Model training complete and saved.")

def predict_and_store(spark):
    """Loads the model, predicts on a live stream, and stores results."""
    print(f"Loading model from {MODEL_PATH}...")
    model = PipelineModel.load(MODEL_PATH)
    
    df_stream = (spark.readStream
                 .format("kafka")
                 .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
                 .option("subscribe", PREDICTION_TOPIC)
                 # --- ADDED THIS LINE ---
                 .option("startingOffsets", "earliest") # Read all data from the topic
                 .load())

    df_json = df_stream.selectExpr("CAST(value AS STRING) as json")
    df_parsed = df_json.withColumn("data", from_json(col("json"), SCHEMA)).select("data.*")
    
    df_processed = process_dataframe(df_parsed)
    predictions = model.transform(df_processed)
    
    fraudulent_transactions = predictions
    
    output_df = fraudulent_transactions.select(
        "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "nameDest", "oldbalanceDest", "newbalanceDest", "prediction"
    )

    def write_to_postgres(batch_df, batch_id):
        print(f"Writing batch {batch_id} to PostgreSQL...")
        (batch_df.write
         .jdbc(url=POSTGRES_URL, table=POSTGRES_TABLE, mode="append", properties=POSTGRES_PROPERTIES))

    query = (output_df.writeStream
             .foreachBatch(write_to_postgres)
             .outputMode("update")
             .start())
             
    print("Prediction pipeline started. Waiting for data...")
    query.awaitTermination()


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ["train", "predict"]:
        print("Usage: spark-submit app.py [train|predict]")
        sys.exit(1)

    mode = sys.argv[1]
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    if mode == "train":
        df = (spark.read
              .format("kafka")
              .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
              .option("subscribe", TRAINING_TOPIC)
              .option("startingOffsets", "earliest")
              .load())

        df_json = df.selectExpr("CAST(value AS STRING) as json")
        df_parsed = df_json.withColumn("data", from_json(col("json"), SCHEMA)).select("data.*")
        
        df_parsed.cache()
        count = df_parsed.count()
        print(f"Total records read for training: {count}")
        
        if count > 0:
            train_model(spark, df_parsed)
        else:
            print("No data found in training topic. Please run producer_train.py first.")
    
    elif mode == "predict":
        predict_and_store(spark)