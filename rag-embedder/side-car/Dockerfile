FROM public.ecr.aws/aws-observability/aws-otel-collector:latest

# Copy your collector config
COPY otel-config.yaml /etc/otel/config.yaml

# Use default entrypoint (/otelcol) and pass config argument
CMD ["--config=/etc/otel/config.yaml"]


