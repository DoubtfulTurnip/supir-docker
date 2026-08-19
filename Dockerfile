FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    SUPIR_MODELS_DIR=/workspace/models

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv git wget \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Application code only - no model weights are baked into the image.
# Weights are downloaded at container start into a mounted volume (see docker/entrypoint.sh),
# in line with the SUPIR licence's non-commercial redistribution terms.
COPY requirements.txt ./requirements.txt
RUN python3 -m venv venv && \
    . venv/bin/activate && \
    pip install --upgrade pip && \
    pip install --prefer-binary -r requirements.txt

COPY . .
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh && mkdir -p ${SUPIR_MODELS_DIR}

EXPOSE 6688

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
