# Generic scientific runtime. No task-specific sources, datasets, keys or host tools.
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
RUN apt-get update && apt-get install -y --no-install-recommends \
      bash util-linux procps iptables r-base-core r-cran-survival ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /opt/ama/requirements.lock
RUN pip install --no-cache-dir -r /opt/ama/requirements.lock \
    && pip freeze > /opt/ama/python-installed.txt \
    && dpkg-query -W > /opt/ama/debian-installed.txt \
    && useradd --uid 1000 --create-home scientist
ENV PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/matplotlib
USER 1000:1000
WORKDIR /work
CMD ["swerex-remote", "--host", "0.0.0.0", "--port", "8000", "--auth-token", "required-at-launch"]
