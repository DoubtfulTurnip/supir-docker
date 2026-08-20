FROM nvidia/cuda:13.0.2-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    SUPIR_MODELS_DIR=/workspace/models

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Application code only - no model weights are baked into the image.
# Weights are downloaded at container start into a mounted volume (see docker/entrypoint.sh),
# in line with the SUPIR licence's non-commercial redistribution terms.
COPY requirements.txt ./requirements.txt
RUN python3 -m venv venv && \
    . venv/bin/activate && \
    pip install --upgrade 'pip>=26.0' && \
    pip install --prefer-binary -r requirements.txt

COPY . .
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh && mkdir -p ${SUPIR_MODELS_DIR} && \
    /workspace/venv/bin/python -m pip check

EXPOSE 6688

HEALTHCHECK --interval=30s --timeout=5s --start-period=30m --retries=3 \
    CMD /workspace/venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:6688/', timeout=3)" || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
