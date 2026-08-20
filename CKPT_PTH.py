import os

MODELS_DIR = os.environ.get("SUPIR_MODELS_DIR", "/workspace/models")
LLAVA_MODEL_PATH = os.path.join(MODELS_DIR, "LLaVA v1.5 7B")
LLAVA_CLIP_PATH = os.path.join(MODELS_DIR, "LLaVA CLIP")
SDXL_CLIP1_PATH = os.path.join(MODELS_DIR, "SDXL CLIP Encoder-1")
SDXL_CLIP2_CKPT_PTH = os.path.join(MODELS_DIR, "SDXL CLIP Encoder-2", "open_clip_pytorch_model.bin")
