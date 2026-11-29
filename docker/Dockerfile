# indic-ocr-harness: the local OCR app with Bodhan and Patram (code and Python environments only; no model weights).
#
#   docker compose up --build           # then open http://127.0.0.1:8000
#
# Two Python environments: /opt/venv (the harness, Bodhan, the app; transformers 5.7) and /opt/patram-env (the Patram
# worker; transformers 4.57.6). Weights, the int8 cache and the app's jobs live in the /data volume.
# BASE: another Python 3.12 Debian image, e.g. mirror.gcr.io/library/python:3.12-slim-bookworm if Docker Hub rate-limits you.
ARG BASE=python:3.12-slim-bookworm
FROM ${BASE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    INDIC_OCR_HARNESS_HOME=/data \
    HF_HOME=/data/hf \
    INDIC_OCR_PATRAM_PYTHON=/opt/patram-env/bin/python \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 ocr \
    && mkdir -p /data && chown ocr:ocr /data

# Patram worker environment first: it changes least often.
COPY src/indic_ocr_harness/patram/requirements.txt /tmp/patram-requirements.txt
RUN python -m venv /opt/patram-env \
    && /opt/patram-env/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/patram-requirements.txt

# Main environment: CPU torch, then the harness with the app extra.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1" "torchvision==0.29.1"
COPY pyproject.toml README.md LICENSE NOTICE CHANGELOG.md /src/
COPY src /src/src
RUN /opt/venv/bin/pip install "/src[app]" && rm -rf /src

USER ocr
WORKDIR /home/ocr
# Fails the build if either environment cannot import its model code.
RUN INDIC_OCR_HARNESS_HOME=/tmp/check indic-ocr-harness doctor > /tmp/doctor.json \
    && python -c "import json; d = json.load(open('/tmp/doctor.json')); assert d['patram_env'].get('ready'), d; print(d['patram_env']['versions'])" \
    && rm -rf /tmp/check /tmp/doctor.json

VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1
# 0.0.0.0 inside the container; compose.yaml publishes the port on 127.0.0.1 only.
CMD ["indic-ocr-harness", "app", "--host", "0.0.0.0", "--port", "8000", "--no-browser"]
