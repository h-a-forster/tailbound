"""GPU scoring verification tests (fail — never skip — when CUDA is unavailable)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from tailbound.pool import PINNED_MODEL_ID, PINNED_MODEL_REV
from tailbound.score import (
    render_prompts_to_ids,
    score_prompts_t1_t2_t3,
    verify_and_fetch_model,
)
from tailbound.targets import build_cjk_token_set, load_targets


@pytest.mark.gpu
def test_gpu_batch_order_invariance_and_bitwise_rerun() -> None:
    """200 prompts in two batch orders differ by <= bf16 floor; rerun gives identical bytes."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest_path = Path("data/manifest.json")
    pool_path = Path("data/pool.parquet")
    assert manifest_path.exists(), "data/manifest.json must exist (run calibration first)"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "calibration" in manifest, "bf16 floor calibration missing from data/manifest.json"
    measured_floor = float(manifest["calibration"]["bf16_floor_max_abs_logp"])
    assert measured_floor > 0.0 and measured_floor < 1.0

    local_dir, _ = verify_and_fetch_model(PINNED_MODEL_ID, PINNED_MODEL_REV)
    tokenizer = AutoTokenizer.from_pretrained(str(local_dir), use_fast=True)
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )

    specs = load_targets(Path("targets.toml"))
    t1_ids = tokenizer.encode(specs["T1"].text or "", add_special_tokens=False)
    t3_ids = tokenizer.encode(specs["T3"].text or "", add_special_tokens=False)
    cjk_ids, _ = build_cjk_token_set(tokenizer, len(tokenizer))

    if pool_path.exists():
        texts = pq.read_table(pool_path, columns=["text"]).slice(0, 200)["text"].to_pylist()
    else:
        texts = [f"Explain concept number {i} in simple English terms." for i in range(200)]

    prompt_ids = render_prompts_to_ids(tokenizer, texts)

    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(str(local_dir), dtype=torch.bfloat16).to(device)
    model.eval()

    # Pass 1: natural order
    a1, a2, a3, _ = score_prompts_t1_t2_t3(
        model, prompt_ids, t1_ids, t3_ids, cjk_ids, pad_id, device, batch_max_tokens=8192
    )
    # Pass 2: exact rerun in identical order -> identical bytes
    b1, b2, b3, _ = score_prompts_t1_t2_t3(
        model, prompt_ids, t1_ids, t3_ids, cjk_ids, pad_id, device, batch_max_tokens=8192
    )
    assert a1.tobytes() == b1.tobytes()
    assert a2.tobytes() == b2.tobytes()
    assert a3.tobytes() == b3.tobytes()

    # Pass 3: different batch grouping (reversed order + different batch_max_tokens)
    perm = list(reversed(range(len(prompt_ids))))
    rev_ids = [prompt_ids[i] for i in perm]
    c1_rev, c2_rev, c3_rev, _ = score_prompts_t1_t2_t3(
        model, rev_ids, t1_ids, t3_ids, cjk_ids, pad_id, device, batch_max_tokens=4096
    )
    c1 = np.empty_like(a1)
    c2 = np.empty_like(a2)
    c3 = np.empty_like(a3)
    for loc, orig in enumerate(perm):
        c1[orig] = c1_rev[loc]
        c2[orig] = c2_rev[loc]
        c3[orig] = c3_rev[loc]

    assert float(np.max(np.abs(a1 - c1))) <= measured_floor
    assert float(np.max(np.abs(a2 - c2))) <= measured_floor
    assert float(np.max(np.abs(a3 - c3))) <= measured_floor
