**AWS RAG Pipeline sample**

This repository features a sample serverless event-driven flow to implement a RAG pipeline using lambda functions, ECS (Farget), PineconeDB and S3 buckets

This is the sample application to show how AWS Bedrock model can be used to implement the RAG pipeline in a serverless application

The application contains multiple child applications.
1. RAG-Embedder
2. lambdas (Text extreation and Query)
3. cloudwatch exporter

Here is the high-level architecture of the application
![alt text](image.png)


**AWS services used**
1. AWS S3
2. Lambda
3. ECS - Farget
4. Clodwatch
5. EC2 (optional to host Prometheus and Grafana)
6. AWS Bedrock
7. Secrets Manager
8. API Gateway

**Deployment**
1. Go to the folder **lambdas** 
2. Update the secrets manager ARN to the actual one in template.yml on line #339
2. Run command ```sam build``` this will build the application
3. once build scucessfully, run ```sam deploy --guided ``` and provide the answers to the prompts

this is the main template which will create major resources of the stack
once done, deploy the ECS task

1. Go to root folder and deploy the ecs-task-definition.yaml in using cloudformation.

**Running the application**
Once everything is setup, dorp few sample txt files in the /uploads folder of the bucket which will triger the text-extract function and the ecs task to generate the embeddings.

You can query the embeddings by the query function via api-gateway.

