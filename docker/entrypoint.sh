#!/usr/bin/env bash
set -Eeuo pipefail

MODEL_DIR="${SUPIR_MODELS_DIR:-/workspace/models}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-2}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

source /workspace/venv/bin/activate

download_snapshot() {
    local name="$1" repo="$2" revision="$3" target="$4" required="$5"
    shift 5
    local marker="$target/.supir-download-complete-$revision"
    if [[ -f "$marker" && -s "$target/$required" ]]; then
        echo "Model '$name' is complete; skipping."
        return
    fi
    echo "Downloading '$name' (resumable, revision $revision)..."
    mkdir -p "$target"
    python /workspace/docker/download_model.py --repo "$repo" --revision "$revision" \
        --target "$target" --required "$required" --max-workers "$HF_MAX_WORKERS" "$@"
    touch "$marker"
}

if [[ "${SUPIR_SKIP_MODEL_DOWNLOAD:-0}" != "1" ]]; then
    download_snapshot "LLaVA CLIP" "openai/clip-vit-large-patch14-336" \
        "ce19dc912ca5cd21c8a653c79e251e808ccabcd1" "$MODEL_DIR/LLaVA CLIP" \
        "pytorch_model.bin" --include '*.json' --include '*.txt' --include 'pytorch_model.bin'
    download_snapshot "LLaVA v1.5 7B" "liuhaotian/llava-v1.5-7b" \
        "4481d270cc22fd5c4d1bb5df129622006ccd9234" "$MODEL_DIR/LLaVA v1.5 7B" \
        "pytorch_model.bin.index.json" --include '*.json' --include 'tokenizer.model' --include 'pytorch_model-*.bin'
    download_snapshot "SDXL base 1.0" "stabilityai/stable-diffusion-xl-base-1.0" \
        "462165984030d82259a11f4367a4eed129e94a7b" "$MODEL_DIR/SDXL base 1.0_0.9vae" \
        "sd_xl_base_1.0_0.9vae.safetensors" --include 'sd_xl_base_1.0_0.9vae.safetensors'
    download_snapshot "SDXL CLIP Encoder-1" "openai/clip-vit-large-patch14" \
        "32bd64288804d66eefd0ccbe215aa642df71cc41" "$MODEL_DIR/SDXL CLIP Encoder-1" \
        "pytorch_model.bin" --include '*.json' --include '*.txt' --include 'pytorch_model.bin'
    download_snapshot "SDXL CLIP Encoder-2" "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k" \
        "743c27bd53dfe508a0ade0f50698f99b39d03bec" "$MODEL_DIR/SDXL CLIP Encoder-2" \
        "open_clip_pytorch_model.bin" --include '*.json' --include '*.txt' --include 'open_clip_pytorch_model.bin'
    download_snapshot "SUPIR checkpoints" "ashleykleynhans/SUPIR" \
        "5b1d461370fcf28c8491ab229dea3c145e719856" "$MODEL_DIR/Supir-Models" \
        "SUPIR-v0Q.ckpt" --include 'SUPIR-v0F.ckpt' --include 'SUPIR-v0Q.ckpt'
    mkdir -p "$MODEL_DIR/Supir-Models/SUPIR-v0F" "$MODEL_DIR/Supir-Models/SUPIR-v0Q"
    ln -f "$MODEL_DIR/Supir-Models/SUPIR-v0F.ckpt" "$MODEL_DIR/Supir-Models/SUPIR-v0F/SUPIR-v0F.ckpt"
    ln -f "$MODEL_DIR/Supir-Models/SUPIR-v0Q.ckpt" "$MODEL_DIR/Supir-Models/SUPIR-v0Q/SUPIR-v0Q.ckpt"
else
    echo "SUPIR_SKIP_MODEL_DOWNLOAD=1; validating existing model files."
fi

required_files=(
    "$MODEL_DIR/LLaVA CLIP/pytorch_model.bin"
    "$MODEL_DIR/LLaVA v1.5 7B/pytorch_model.bin.index.json"
    "$MODEL_DIR/SDXL base 1.0_0.9vae/sd_xl_base_1.0_0.9vae.safetensors"
    "$MODEL_DIR/SDXL CLIP Encoder-1/pytorch_model.bin"
    "$MODEL_DIR/SDXL CLIP Encoder-2/open_clip_pytorch_model.bin"
    "$MODEL_DIR/Supir-Models/SUPIR-v0F/SUPIR-v0F.ckpt"
    "$MODEL_DIR/Supir-Models/SUPIR-v0Q/SUPIR-v0Q.ckpt"
)
for file in "${required_files[@]}"; do
    [[ -s "$file" ]] || { echo "Required model file is missing or empty: $file" >&2; exit 1; }
done

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Verify the NVIDIA Windows driver and WSL Docker GPU integration.")
print(f"CUDA ready: {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
PY

echo "Models validated. Starting SUPIR..."
exec python gradio_demo.py --ip 0.0.0.0 --port 6688 --use_image_slider \
    --loading_half_params --load_8bit_llava --use_tile_vae --log_history "$@"
