import json
import boto3
import os
import urllib.parse
import docx
import logging
import time

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client('s3')
textract_client = boto3.client('textract')
cloudwatch = boto3.client("cloudwatch")

def publish_metric(metric_name, value, dimensions=None):
    if dimensions is None:
        dimensions = []

    cloudwatch.put_metric_data(
        Namespace="VectorDBPlatform",
        MetricData=[
            {
                "MetricName": metric_name,
                "Dimensions": dimensions,
                "Value": value,
                "Unit": "Count" if "Duration" not in metric_name else "Milliseconds"
            }
        ]
    )

def lambda_handler(event, context):
    start_time = time.time()
    logger.info(f"Received event: {json.dumps(event)}")

    publish_metric("TextExtractionInvocations", 1)

    bucket = event['Records'][0]['s3']['bucket']['name']
    key = urllib.parse.unquote_plus(event['Records'][0]['s3']['object']['key'])
    output_prefix = os.getenv("OUTPUT_PREFIX", "processed/")
    output_key = f"{output_prefix}{os.path.basename(key)}.txt"

    try:
        # Download file
        download_path = f"/tmp/{os.path.basename(key)}"
        s3.download_file(bucket, key, download_path)

        # Extract text from file
        file_ext = os.path.splitext(key)[1].lower()
        publish_metric("TextExtractionFileType", 1, [{"Name": "FileType", "Value": file_ext}])

        text = extract_text(download_path, key)

        # Upload processed text
        s3.put_object(
            Bucket=bucket,
            Key=output_key,
            Body=text.encode("utf-8")
        )

        publish_metric("TextExtractionSuccess", 1)
        duration = (time.time() - start_time) * 1000
        publish_metric("TextExtractionDurationMs", duration)

        return {
            'statusCode': 200,
            'body': json.dumps({'message': 'Text extraction complete', 'output': output_key})
        }

    except Exception as e:
        logger.error(f"Error during text extraction: {e}")
        publish_metric("TextExtractionFailure", 1)

        duration = (time.time() - start_time) * 1000
        publish_metric("TextExtractionDurationMs", duration)

        raise e
        


def extract_text(file_path, key):
    ext = os.path.splitext(key)[1].lower()

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    elif ext == ".pdf":
        with open(file_path, "rb") as document:
            response = textract_client.detect_document_text(Document={'Bytes': document.read()})
        text_blocks = [item["Text"] for item in response["Blocks"] if item["BlockType"] == "LINE"]
        return "\n".join(text_blocks)

    elif ext == ".docx":
        document = docx.Document(file_path)
        return "\n".join([para.text for para in document.paragraphs])

    else:
        return "Unsupported file type for text extraction."
