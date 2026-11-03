# ARM64/GB10 image must be tested on the target before deployment.
FROM nvcr.io/nvidia/pytorch:25.10-py3
WORKDIR /app
COPY deploy/medgemma-mri/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml /app/
COPY src /app/src
RUN pip install --no-deps .
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/cache/huggingface
CMD ["uvicorn", "ama.medgemma_mri.service:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8771", "--workers", "1", "--limit-concurrency", "4", "--timeout-keep-alive", "5", "--no-access-log"]
