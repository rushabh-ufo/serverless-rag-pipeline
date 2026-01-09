import json
import boto3
import os
import time
from pinecone import Pinecone
import logging

from aws_lambda_powertools import Metrics
from aws_lambda_powertools.metrics import MetricUnit

logger = logging.getLogger()
logger.setLevel(logging.INFO)


# Metrics
metrics = Metrics(namespace="RAGPlatform", service="QueryLambda")

# --- AWS Clients ---
bedrock = boto3.client("bedrock-runtime", region_name=os.environ.get("REGION", "us-east-1"))

def get_secret():
    secret_name = os.environ.get("SECRET_NAME", "pinecone-config")
    client = boto3.client("secretsmanager", region_name="us-east-1")
    response = client.get_secret_value(SecretId=secret_name)
    return json.loads(response["SecretString"])

def get_embedding(text: str):
    start = time.time()

    body = json.dumps({"inputText": text})
    response = bedrock.invoke_model(
        modelId="amazon.titan-embed-text-v1",
        body=body
    )
    embedding_response = json.loads(response["body"].read())

    # Metric: Embedding latency
    metrics.add_metric(
        name="EmbeddingLatencyMs",
        value=(time.time() - start) * 1000,
        unit=MetricUnit.Milliseconds
    )

    return embedding_response["embedding"]

def query_pinecone(embedding):
    secret = get_secret()
    pc = Pinecone(api_key=secret["PINECONE_API_KEY"])
    index = pc.Index(secret["PINECONE_INDEX_NAME"])

    start = time.time()

    result = index.query(vector=embedding, top_k=3, include_metadata=True)

    # Metric: Pinecone query latency
    metrics.add_metric(
        name="PineconeQueryLatencyMs",
        value=(time.time() - start) * 1000,
        unit=MetricUnit.Milliseconds
    )

    # Metric: number of matches returned
    metrics.add_metric(
        name="MatchesReturned",
        value=len(result.get("matches", [])),
        unit=MetricUnit.Count
    )

    return result

def generate_answer(question: str, context: str):
    start = time.time()

    prompt = f"""You are an assistant that answers based on the provided context.
    Context:
    {context}
    
    Question: {question}
    Answer:"""

    response = bedrock.invoke_model(
        modelId="amazon.titan-text-express-v1",
        body=json.dumps({
            "inputText": prompt,
            "textGenerationConfig": {
                "maxTokenCount": 512,
                "temperature": 0.7,
                "topP": 0.9
            }
        })
    )
    model_response = json.loads(response['body'].read())

    # Metric: LLM Answer Latency
    metrics.add_metric(
        name="LLMAnswerLatencyMs",
        value=(time.time() - start) * 1000,
        unit=MetricUnit.Milliseconds
    )

    return model_response['results'][0]['outputText']

@metrics.log_metrics  # <-- auto-publish metrics
def lambda_handler(event, context):
    request_start = time.time()

    logger.info(f"Received event: {event}")

    metrics.add_metric(name="QueryReceived", value=1, unit=MetricUnit.Count)

    body = json.loads(event.get("body", "{}"))
    query = body.get("query")

    if not query:
        metrics.add_metric(name="QueryMissing", value=1, unit=MetricUnit.Count)
        return {"statusCode": 400, "body": json.dumps({"error": "Query not provided"})}

    embedding = get_embedding(query)
    results = query_pinecone(embedding)

    # Build context from top results
    matches = results.get("matches", [])
    context_text = "\n\n".join([m["metadata"].get("text", "") for m in matches])

    answer = generate_answer(query, context_text)
    

    # End-to-end latency metric
    metrics.add_metric(
        name="TotalQueryLatencyMs",
        value=(time.time() - request_start) * 1000,
        unit=MetricUnit.Milliseconds
    )

    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps({
            "query": query,
            "answer": answer,
            "sources": [m["metadata"].get("source") for m in matches]
        })
    }
