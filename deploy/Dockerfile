# Only the exported, committed allowlist context is supported; see ama deployment context.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:6dd8b6dab6b3adc7812bab69eca5dbdc1a5cc690ad28306d234ffb4ef8ac9753
FROM ${PYTHON_IMAGE} AS wheel
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /build
COPY deploy/locks/build.txt /build/build.txt
RUN python -m pip install --require-hashes --only-binary=:all: -r build.txt
COPY pyproject.toml /build/
COPY src /build/src
RUN python -m pip wheel --no-deps --no-build-isolation --wheel-dir /wheels .

FROM ${PYTHON_IMAGE} AS runtime
ARG PYTHON_IMAGE
ARG CODE_SHA
ARG CONTEXT_SHA256
ARG LOCK_SHA256
ARG BUILD_LOCK_SHA256
RUN python -c "import re; assert re.fullmatch('[0-9a-f]{40}', '${CODE_SHA}'); assert re.fullmatch('[0-9a-f]{64}', '${CONTEXT_SHA256}')"
LABEL org.opencontainers.image.revision=${CODE_SHA} \
      org.opencontainers.image.source="https://github.com/Algnite-Solutions/aignite-medical-harness" \
      org.ama.context.sha256=${CONTEXT_SHA256} \
      org.ama.base.image=${PYTHON_IMAGE} \
      org.ama.dependencies.sha256=${LOCK_SHA256} \
      org.ama.build-dependencies.sha256=${BUILD_LOCK_SHA256} \
      org.ama.protocol="ama-tools-v1"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 HOME=/tmp
RUN groupadd --gid 10001 ama && useradd --uid 10001 --gid 10001 --no-create-home ama
WORKDIR /work

FROM runtime AS harness
LABEL org.ama.image.role="harness"
COPY deploy/locks/harness.txt /opt/ama/requirements.txt
RUN python -m pip install --require-hashes --only-binary=:all: -r /opt/ama/requirements.txt
COPY --from=wheel /wheels /wheels
RUN python -m pip install --no-deps /wheels/*.whl && rm -rf /wheels
USER 10001:10001
ENTRYPOINT ["ama"]
CMD ["--help"]

FROM runtime AS tools
LABEL org.ama.image.role="tools"
COPY deploy/locks/tools.txt /opt/ama/requirements.txt
RUN python -m pip install --require-hashes --only-binary=:all: -r /opt/ama/requirements.txt
COPY --from=wheel /wheels /wheels
RUN python -m pip install --no-deps /wheels/*.whl && rm -rf /wheels
USER 10001:10001
ENTRYPOINT ["ama"]
CMD ["tools", "serve", "--config", "/etc/ama/server.json"]
