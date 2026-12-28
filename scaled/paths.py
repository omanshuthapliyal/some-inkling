"""Where things live. Override the big folders with environment variables if the disk layout differs."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("SIE_MODELS_DIR", ROOT / "models"))
DATA_DIR = Path(os.environ.get("SIE_DATA_DIR", ROOT / "data"))
RESULTS = Path(os.environ.get("SIE_RESULTS_DIR", ROOT / "results"))
CONFIGS = ROOT / "configs"

# name -> (Hugging Face repo, file). These are the exact files used on the Mac study.
MODEL_FILES = {
    "varloop": ("ggml-org/TML-d24-varloop-research-GGUF", "TML-d24-varloop-research-IQ4_NL.gguf"),
    "inkling2mini": ("ggml-org/Inkling-2-Mini-GGUF", "Inkling-2-Mini-IQ4_NL.gguf"),
    "qwen38": ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_M.gguf"),
    "gemma4": ("google/gemma-4-31B-it-qat-q4_0-gguf", "gemma-4-31B_q4_0-it.gguf"),
}
LOOPED = {"varloop"}          # models whose loop count can be overridden at load
MAX_PASSES = 6                # llama.cpp asserts at load above 6; the model was trained with 1 to 5


def model_path(name: str) -> Path:
    return MODELS_DIR / name / MODEL_FILES[name][1]


def exp_dir(exp: str, smoke: bool = False) -> Path:
    d = RESULTS / (f"smoke_{exp}" if smoke else exp)
    (d / "raw").mkdir(parents=True, exist_ok=True)
    (d / "report").mkdir(parents=True, exist_ok=True)
    return d
