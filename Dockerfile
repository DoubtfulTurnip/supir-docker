FROM nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701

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
COPY requirements.txt requirements-pillow.txt ./
RUN python3 -m venv venv && \
    . venv/bin/activate && \
    pip install --upgrade 'pip>=26.0' && \
    pip install --prefer-binary -r requirements.txt && \
    pip install --no-deps -r requirements-pillow.txt

COPY . .
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
# gradio caps Pillow below 13, but every Pillow 12 release has open advisories fixed only in 13.
# requirements-pillow.txt installs Pillow 13 on top, so that one known pin is ignored here.
RUN chmod +x /usr/local/bin/entrypoint.sh && mkdir -p ${SUPIR_MODELS_DIR} && \
    out=$(/workspace/venv/bin/python -m pip check 2>&1 | grep -v -e '^No broken requirements' -e '^gradio .* requirement pillow' || true) && \
    if [ -n "$out" ]; then echo "$out"; exit 1; fi

EXPOSE 6688

HEALTHCHECK --interval=30s --timeout=5s --start-period=30m --retries=3 \
    CMD /workspace/venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:6688/', timeout=3)" || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
