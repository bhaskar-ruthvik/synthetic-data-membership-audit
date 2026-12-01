from __future__ import annotations

import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# "auto" picks CUDA, then MPS, then CPU.
def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Called at the start of every run.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Used wherever a model is loaded (teacher, scorer, students): float32 on CPU, bfloat16 otherwise.
def load_model(name: str, revision: str, device: torch.device, dtype: torch.dtype | None = None):
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    dtype = dtype or (torch.float32 if device.type == "cpu" else torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
    return model.to(device).eval(), tokenizer
