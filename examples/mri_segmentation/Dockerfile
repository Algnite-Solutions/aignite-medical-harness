# Supply an ARM64/CUDA PyTorch image verified on the actual DGX before building.
ARG CUDA_BASE
FROM ${CUDA_BASE}
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY examples/mri_segmentation/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir git+https://github.com/wasserth/TotalSegmentator.git@c59be95b839252dd993e1e32ff3369168d9f4eab
COPY examples/mri_segmentation /app/examples/mri_segmentation
ENV TOTALSEG_WEIGHTS_PATH=/weights TOTALSEG_HOME_DIR=/tmp/totalseg
ENTRYPOINT []
CMD ["uvicorn", "examples.mri_segmentation.service:from_env", "--factory", "--host", "0.0.0.0", "--port", "8093", "--workers", "1", "--no-access-log"]
