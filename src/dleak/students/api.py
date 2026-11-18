from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from dleak.attacks.scorer import Scorer
from dleak.config import Config
from dleak.io import StudentInfo, read_release, read_student_info, write_student_info
from dleak.runtime import load_model, resolve_device, set_seed

# A student is trained on every token of MESSAGE text TOPIC label, so one model serves the student
# likelihood attack (the message part), sampling (from MESSAGE) and label prediction (after TOPIC).
MESSAGE, TOPIC = "Message:", "\nTopic:"
STUDENT_DTYPE = torch.float32  # for attacking students and their base model


# Used by training and by the student attacks.
def example(text: str, label: str) -> str:
    return f"{MESSAGE} {text}{TOPIC} {label}"


# Trains target and shadow students alike, from the release's public samples only. Returns
# out_dir; a student that already finished is not retrained.
def train_student(release_dir: str | Path, config: Config, out_dir: str | Path, seed: int) -> Path:
    out_dir = Path(out_dir)
    t, m = config.training, config.models
    if (out_dir / "student.json").exists():
        info = read_student_info(out_dir)
        setting = (str(release_dir), m.student, m.student_revision, seed, dataclasses.asdict(t))
        if (info.release_dir, info.model, info.revision, info.seed, info.training) != setting:
            raise ValueError(f"{out_dir} holds a student of another release or setting")
        return out_dir
    set_seed(seed)
    model, tok = load_model(m.student, m.student_revision, resolve_device(config.device))
    lora = LoraConfig(
        r=t.lora_rank,
        lora_alpha=t.lora_alpha,
        lora_dropout=t.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.train()
    tok.padding_side = "right"
    texts = [example(x, y) + tok.eos_token for x, y in read_release(release_dir).public_samples()]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t.learning_rate)
    steps = t.epochs * math.ceil(len(texts) / t.batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 - step / steps)
    rng = random.Random(seed)
    for _ in range(t.epochs):
        rng.shuffle(texts)
        for start in range(0, len(texts), t.batch_size):
            batch = tok(
                texts[start : start + t.batch_size],
                add_special_tokens=False,
                padding=True,
                truncation=True,
                max_length=t.max_length,
                return_tensors="pt",
            ).to(model.device)
            labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
            model(**batch, labels=labels).loss.backward()
            opt.step()
            schedule.step()
            opt.zero_grad()

    model.save_pretrained(out_dir)
    info = StudentInfo(
        release_dir=str(release_dir),
        model=m.student,
        revision=m.student_revision,
        seed=seed,
        training=dataclasses.asdict(t),
        num_samples=len(texts),
    )
    write_student_info(out_dir, info)
    return out_dir


# The trained student as a scorer, for the student attacks and utility evaluation. Loaded in
# float32: merging the LoRA update into bfloat16 weights would round much of it away.
def student_scorer(
    student_dir: str | Path,
    device: torch.device,
    cache_path: str | Path | None = None,
    batch_size: int = 8,
) -> Scorer:
    info = read_student_info(student_dir)
    model, tok = load_model(info.model, info.revision, device, STUDENT_DTYPE)
    model = PeftModel.from_pretrained(model, student_dir).merge_and_unload().eval()
    model_id = f"student:{Path(student_dir).resolve()}:{STUDENT_DTYPE}"
    return Scorer(model, tok, model_id, cache_path, batch_size)


# Utility: the student's label for each message is the most likely label after TOPIC.
def predict_labels(student: Scorer, texts: Sequence[str], labels: Sequence[str]) -> list[str]:
    eos = student.tokenizer.eos_token
    pairs = [(f"{MESSAGE} {x}{TOPIC}", f" {y}{eos}") for x in texts for y in labels]
    logprobs, _ = student.score(pairs)
    best = logprobs.reshape(len(texts), len(labels)).argmax(axis=1)
    return [labels[i] for i in best]
