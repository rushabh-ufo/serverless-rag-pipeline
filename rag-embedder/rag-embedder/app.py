import boto3
import os
import json
import logging
import sys
import time
from pinecone import Pinecone
from botocore.exceptions import ClientError

# -------- Prometheus Metrics --------
from prometheus_client import Counter, Histogram, Gauge, start_http_server

# Worker-level metrics
SQS_MESSAGES_RECEIVED = Counter(
    "embedding_worker_messages_received",
    "Total number of SQS messages received"
)
SQS_MESSAGES_PROCESSED = Counter(
    "embedding_worker_messages_processed",
    "Total number of SQS messages processed successfully"
)
SQS_MESSAGES_FAILED = Counter(
    "embedding_worker_messages_failed",
    "Total number of SQS messages that failed"
)

# Embedding metrics
CHUNKS_CREATED = Counter(
    "embedding_chunks_generated",
    "Total number of text chunks created"
)
VECTOR_UPSERTS = Counter(
    "embedding_vector_upserts",
    "Number of vectors successfully upserted"
)
EMBEDDING_ERRORS = Counter(
    "embedding_model_errors",
    "Number of embedding model failures"
)

EMBEDDING_LATENCY = Histogram(
    "embedding_processing_duration_seconds",
    "Processing time for embedding operations"
)

# SQS Polling metrics
SQS_POLL_CYCLES = Counter(
    "sqs_poll_cycles",
    "Number of SQS polling cycles"
)
SQS_EMPTY_POLLS = Counter(
    "sqs_empty_polls",
    "Number of empty SQS polls"
)

# ---------------- Logging Setup ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ---------------- AWS Clients ----------------
s3 = boto3.client("s3")
sqs = boto3.client("sqs")
secrets_client = boto3.client("secretsmanager")
bedrock = boto3.client(
    "bedrock-runtime",
    region_name=os.environ.get("REGION", "us-east-1")
)

# ---------------- Environment ----------------
QUEUE_URL = os.environ.get("QUEUE_URL")
SECRET_NAME = os.environ.get("SECRET_NAME", "pinecone-config")
POLL_INTERVAL = int(os.environ.get("POLL_INTERVAL", "10"))

cloudwatch = boto3.client("cloudwatch")


# ---------------- CloudWatch Helper ----------------
def cw_metric(name, value, unit="Count"):
    cloudwatch.put_metric_data(
        Namespace="VectorDBPlatform",
        MetricData=[{
            "MetricName": name,
            "Value": value,
            "Unit": unit
        }]
    )


# ---------------- Secrets Loader ----------------
def get_secret():
    logger.info(f"Fetching secret: {SECRET_NAME}")
    try:
        response = secrets_client.get_secret_value(SecretId=SECRET_NAME)
        return json.loads(response["SecretString"])
    except Exception as e:
        logger.error(f"Failed to retrieve secret {SECRET_NAME}: {e}")
        raise


# ---------------- Pinecone ----------------
def get_pinecone_index():
    secret = get_secret()

    api_key = secret["PINECONE_API_KEY"]
    index_name = secret["PINECONE_INDEX_NAME"]

    pc = Pinecone(api_key=api_key)
    existing = [i["name"] for i in pc.list_indexes()]
    logger.info(f"Existing Pinecone indexes: {existing}")

    if index_name not in existing:
        logger.info(f"Creating index {index_name} ...")
        pc.create_index_for_model(
            name=index_name,
            cloud="aws",
            region="us-east-1",
            embed={
                "model": "amazon.titan-embed-text-v1",
                "field_map": {"text": "chunk_text"}
            }
        )

    return pc.Index(index_name)


# ---------------- Bedrock Embeddings ----------------
def get_embedding(text: str):
    try:
        body = json.dumps({"inputText": text})
        response = bedrock.invoke_model(
            modelId="amazon.titan-embed-text-v1",
            body=body
        )
        embedding_response = json.loads(response["body"].read())
        return embedding_response["embedding"]
    except Exception as e:
        EMBEDDING_ERRORS.inc()
        cw_metric("EmbeddingModelErrors", 1)
        logger.error(f"Embedding model error: {e}")
        raise


# ---------------- Process S3 Object ----------------
@EMBEDDING_LATENCY.time()
def process_s3_object(bucket, key, index):
    logger.info(f"Processing S3 object: s3://{bucket}/{key}")

    download_path = f"/tmp/{os.path.basename(key)}"

    try:
        s3.download_file(bucket, key, download_path)
    except ClientError as e:
        logger.error(f"S3 download failed: {e}")
        SQS_MESSAGES_FAILED.inc()
        return

    with open(download_path, "r") as f:
        text = f.read()

    chunks = [text[i:i + 512] for i in range(0, len(text), 512)]
    CHUNKS_CREATED.inc(len(chunks))
    cw_metric("EmbeddingChunks", len(chunks))

    vectors = []
    for idx, chunk in enumerate(chunks):
        emb = get_embedding(chunk)
        vectors.append((f"{key}_{idx}", emb, {"source": key}))
        VECTOR_UPSERTS.inc()

    index.upsert(vectors)
    logger.info(f"Upserted {len(vectors)} vectors for file {key}")

    cw_metric("EmbeddingVectorsUpserted", len(vectors))
    SQS_MESSAGES_PROCESSED.inc()


# ---------------- SQS Poller ----------------
def poll_sqs():
    logger.info("Starting ECS Embedding Worker...")
    index = get_pinecone_index()

    while True:
        SQS_POLL_CYCLES.inc()

        try:
            response = sqs.receive_message(
                QueueUrl=QUEUE_URL,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=10
            )
            logger.info(f"response: {response}")
            messages = response.get("Messages", [])
            logger.info(f"Messages: {messages}");
            if not messages:
                SQS_EMPTY_POLLS.inc()
                time.sleep(POLL_INTERVAL)
                continue


            for msg in messages:
                SQS_MESSAGES_RECEIVED.inc()

                body = json.loads(msg["Body"])
                for record in body.get("Records", []):
                    bucket = record["s3"]["bucket"]["name"]
                    key = record["s3"]["object"]["key"]
                    process_s3_object(bucket, key, index)

                sqs.delete_message(
                    QueueUrl=QUEUE_URL,
                    ReceiptHandle=msg["ReceiptHandle"]
                )
                logger.info("Processed + deleted one SQS message")
               # logger.info("🎉 Task completed successfully. Exiting now…")
               # exit(0)

        except Exception as e:
            logger.exception(f"Error processing SQS messages: {e}")
            SQS_MESSAGES_FAILED.inc()
            cw_metric("EmbeddingWorkerFailures", 1)
            time.sleep(POLL_INTERVAL)

# ---------------- Main Entry ----------------
if __name__ == "__main__":
    # Start Prometheus server
    start_http_server(8000)
    logger.info("📡 Prometheus metrics available at /metrics on port 8000")

    if not QUEUE_URL:
        logger.error("QUEUE_URL environment variable is missing!")
        sys.exit(1)

    poll_sqs()

