"""Verified Qwen3 fetching, LM-head-sliced exact log-prob scoring, and checkpointed GPU runs."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from tailbound.exact import logp_to_psi
from tailbound.pool import PINNED_MODEL_ID, PINNED_MODEL_REV, _load_manifest, _save_manifest
from tailbound.targets import build_cjk_token_set, load_targets

FORBIDDEN_WEIGHT_EXTS = (".bin", ".pt", ".pth", ".pkl", ".pickle")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_and_fetch_model(
    model_id: str = PINNED_MODEL_ID,
    revision: str = PINNED_MODEL_REV,
) -> tuple[Path, dict[str, Any]]:
    """Verify safetensors-only HF repo, download at pinned revision, verify full SHA-256."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.model_info(model_id, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise RuntimeError(f"Revision mismatch: expected {revision}, got {info.sha}")

    siblings = info.siblings or []
    forbidden = [
        s.rfilename for s in siblings if s.rfilename.lower().endswith(FORBIDDEN_WEIGHT_EXTS)
    ]
    if forbidden:
        raise RuntimeError(
            f"Refusing to download repo containing non-safetensors weights: {forbidden}"
        )

    expected_safetensors: dict[str, tuple[int, str]] = {}
    for s in siblings:
        if s.rfilename.endswith(".safetensors"):
            if s.lfs is None or not getattr(s.lfs, "sha256", None):
                raise RuntimeError(f"Missing LFS SHA-256 metadata for {s.rfilename}")
            expected_safetensors[s.rfilename] = (int(s.size or 0), str(s.lfs.sha256))

    if not expected_safetensors:
        raise RuntimeError(f"No .safetensors files found in {model_id}@{revision}")

    local_dir = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=[
                "*.safetensors",
                "*.json",
                "vocab.*",
                "merges.txt",
                "tokenizer.*",
            ],
            ignore_patterns=["*.bin", "*.pt", "*.pth", "*.pkl", "*.pickle"],
        )
    )

    verified_shards: dict[str, dict[str, Any]] = {}
    for fname, (exp_size, exp_sha) in sorted(expected_safetensors.items()):
        fpath = local_dir / fname
        if not fpath.exists():
            raise RuntimeError(f"Expected safetensors shard missing after download: {fpath}")
        actual_size = fpath.stat().st_size
        actual_sha = sha256_file(fpath)
        if actual_sha != exp_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {fname}: expected {exp_sha}, got {actual_sha}"
            )
        if exp_size and actual_size != exp_size:
            raise RuntimeError(f"Size mismatch for {fname}: expected {exp_size}, got {actual_size}")
        verified_shards[fname] = {
            "size_bytes": actual_size,
            "sha256": actual_sha,
            "verified_against_hf_lfs": True,
        }

    meta = {
        "model_id": model_id,
        "revision": revision,
        "safetensors_only_verified": True,
        "shards": verified_shards,
    }
    return local_dir, meta


def score_prefix_batch_from_ids(
    model: Any,
    prompt_id_lists: list[list[int]],
    target_ids: list[int],
    pad_token_id: int,
    device: Any,
    first_token_set_ids: list[int] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Exact teacher-forced log p(target_ids | prompt) via LM-head slicing at target positions.

    Uses right padding + use_cache=False + base transformer hidden states sliced strictly to
    the L_t positions predicting target_ids, followed by fp32 log_softmax.
    Optionally computes logsumexp over first_token_set_ids at the first reply position for free.
    """
    import torch

    if not prompt_id_lists:
        empty = np.empty(0, dtype=np.float64)
        return empty, (empty.copy() if first_token_set_ids is not None else None)
    if not target_ids:
        raise ValueError("target_ids must be non-empty")

    batch_size = len(prompt_id_lists)
    n_tgt = len(target_ids)
    prefix_feed = target_ids[:-1]  # last target token is predicted, not fed

    seq_lens = [len(p) + n_tgt - 1 for p in prompt_id_lists]
    max_len = max(seq_lens)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    prompt_lens = np.empty(batch_size, dtype=np.int64)

    for i, p_ids in enumerate(prompt_id_lists):
        lp = len(p_ids)
        prompt_lens[i] = lp
        seq = p_ids + prefix_feed
        ls = len(seq)
        input_ids[i, :ls] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, :ls] = 1

    input_ids = input_ids.to(device, non_blocking=True)
    attn_mask = attn_mask.to(device, non_blocking=True)

    with torch.inference_mode():
        # Access base transformer directly to avoid computing full-vocab logits at every token
        base = getattr(model, "model", None) or getattr(model, "transformer", None)
        lm_head = getattr(model, "lm_head", None)
        if base is None or lm_head is None:
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            logits_full = out.logits
            pos_idx = (
                torch.tensor(prompt_lens - 1, dtype=torch.long, device=device)[:, None]
                + torch.arange(n_tgt, dtype=torch.long, device=device)[None, :]
            )
            b_idx = torch.arange(batch_size, dtype=torch.long, device=device)[:, None].expand_as(
                pos_idx
            )
            sel_logits = logits_full[b_idx, pos_idx, :].float()
        else:
            out = base(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            hidden = out.last_hidden_state  # (B, max_len, H)
            pos_idx = (
                torch.tensor(prompt_lens - 1, dtype=torch.long, device=device)[:, None]
                + torch.arange(n_tgt, dtype=torch.long, device=device)[None, :]
            )
            b_idx = torch.arange(batch_size, dtype=torch.long, device=device)[:, None].expand_as(
                pos_idx
            )
            sel_hidden = hidden[b_idx, pos_idx, :]  # (B, n_tgt, H)
            sel_logits = lm_head(sel_hidden).float()  # (B, n_tgt, V) in fp32

        # Compute log-softmax in fp32
        log_probs = torch.log_softmax(sel_logits, dim=-1)  # (B, n_tgt, V)

        tgt_t = torch.tensor(target_ids, dtype=torch.long, device=device)  # (n_tgt,)
        # Gather log_probs[:, l, tgt_t[l]] and sum across l
        gathered = log_probs.gather(
            dim=-1, index=tgt_t[None, :, None].expand(batch_size, n_tgt, 1)
        ).squeeze(-1)  # (B, n_tgt)
        prefix_logp = gathered.double().sum(dim=-1).cpu().numpy()

        cjk_logp: NDArray[np.float64] | None = None
        if first_token_set_ids is not None:
            cjk_t = torch.tensor(first_token_set_ids, dtype=torch.long, device=device)
            first_lp = log_probs[:, 0, :]  # (B, V) at first reply position
            raw_cjk = torch.logsumexp(first_lp.index_select(dim=-1, index=cjk_t), dim=-1)
            cjk_np = raw_cjk.double().cpu().numpy()
            # Avoid float32 catastrophic cancellation near p=1 (log p -> 0):
            # for rows with raw_cjk > -1e-3, compute log(1 - exp(logsumexp(non_cjk))) in float64.
            near_one = np.flatnonzero(cjk_np > -1e-3)
            if len(near_one) > 0:
                vocab_size = first_lp.shape[-1]
                non_cjk_mask = torch.ones(vocab_size, dtype=torch.bool, device=device)
                non_cjk_mask[cjk_t] = False
                sub_lp = first_lp[torch.tensor(near_one, dtype=torch.long, device=device)]
                log_q = torch.logsumexp(sub_lp[:, non_cjk_mask], dim=-1).double().cpu().numpy()
                # log(1 - q) = log1p(-exp(log_q)) is exact down to log_q ~ -700
                q = np.exp(np.minimum(log_q, 0.0))
                exact_lp = np.where(log_q < -36.0, -q, np.log1p(-np.minimum(q, 1.0 - 1e-16)))
                cjk_np[near_one] = exact_lp
            cjk_logp = cjk_np

    return prefix_logp, cjk_logp


def score_prompts_t1_t2_t3(
    model: Any,
    prompt_id_lists: list[list[int]],
    t1_ids: list[int],
    t3_ids: list[int],
    cjk_ids: list[int],
    pad_token_id: int,
    device: Any,
    batch_max_tokens: int = 16_384,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int]:
    """Score T1, T2 (free from T1 pass), and T3 over tokenized prompts with length bucketing.

    Returns (t1_logp, t2_logp, t3_logp, total_forward_tokens).
    """
    n_prompts = len(prompt_id_lists)
    if n_prompts == 0:
        e = np.empty(0, dtype=np.float64)
        return e, e.copy(), e.copy(), 0

    # Length-bucketed dynamic batching to minimize padding overhead
    order = sorted(range(n_prompts), key=lambda i: len(prompt_id_lists[i]))
    t1_out = np.empty(n_prompts, dtype=np.float64)
    t2_out = np.empty(n_prompts, dtype=np.float64)
    t3_out = np.empty(n_prompts, dtype=np.float64)

    max_extra = max(len(t1_ids), len(t3_ids)) - 1
    total_tokens = 0
    pos = 0
    while pos < n_prompts:
        batch_indices: list[int] = []
        batch_max_len = 0
        while pos < n_prompts:
            idx = order[pos]
            seq_len = len(prompt_id_lists[idx]) + max_extra
            new_max = max(batch_max_len, seq_len)
            if batch_indices and (len(batch_indices) + 1) * new_max > batch_max_tokens:
                break
            batch_indices.append(idx)
            batch_max_len = new_max
            pos += 1

        batch_prompts = [prompt_id_lists[i] for i in batch_indices]
        b_t1, b_t2 = score_prefix_batch_from_ids(
            model=model,
            prompt_id_lists=batch_prompts,
            target_ids=t1_ids,
            pad_token_id=pad_token_id,
            device=device,
            first_token_set_ids=cjk_ids,
        )
        b_t3, _ = score_prefix_batch_from_ids(
            model=model,
            prompt_id_lists=batch_prompts,
            target_ids=t3_ids,
            pad_token_id=pad_token_id,
            device=device,
            first_token_set_ids=None,
        )
        assert b_t2 is not None
        for loc, orig_idx in enumerate(batch_indices):
            t1_out[orig_idx] = b_t1[loc]
            t2_out[orig_idx] = b_t2[loc]
            t3_out[orig_idx] = b_t3[loc]

        total_tokens += sum(len(p) + len(t1_ids) - 1 for p in batch_prompts)
        total_tokens += sum(len(p) + len(t3_ids) - 1 for p in batch_prompts)

    return t1_out, t2_out, t3_out, total_tokens


def render_prompts_to_ids(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    """Apply Qwen3 chat template (enable_thinking=False) and tokenize without truncation."""
    rendered = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": t}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for t in texts
    ]
    enc = tokenizer(
        rendered, add_special_tokens=False, truncation=False, return_attention_mask=False
    )
    return [list(ids) for ids in enc["input_ids"]]


def run_scoring_pipeline(
    pool_parquet: Path,
    out_dir: Path,
    manifest_path: Path,
    targets_path: Path = Path("targets.toml"),
    model_id: str = PINNED_MODEL_ID,
    model_revision: str = PINNED_MODEL_REV,
    chunk_size: int = 10_000,
    max_prompts: int | None = None,
    calibrate_only: bool = False,
    batch_max_tokens: int = 16_384,
) -> dict[str, Any]:
    """Verified GPU scoring pipeline: CUDA check, SHA-256 verify, bf16 floor, chunked scoring."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 1. Strict CUDA check (never silently fall back to CPU)
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA is required for scoring, got torch={torch.__version__}, "
            f"cuda={torch.version.cuda}, avail={torch.cuda.is_available()}"
        )
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(
        f"[score] GPU: {gpu_name} | torch {torch.__version__} (CUDA {torch.version.cuda})",
        flush=True,
    )

    # 2. Fetch & SHA-256 verify pinned model
    local_dir, model_meta = verify_and_fetch_model(model_id=model_id, revision=model_revision)
    tokenizer = AutoTokenizer.from_pretrained(str(local_dir), use_fast=True)
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )

    # 3. Resolve targets & CJK token set
    specs = load_targets(targets_path)
    t1_text = specs["T1"].text
    t3_text = specs["T3"].text
    assert t1_text is not None and t3_text is not None
    t1_ids = tokenizer.encode(t1_text, add_special_tokens=False)
    t3_ids = tokenizer.encode(t3_text, add_special_tokens=False)
    cjk_ids, cjk_sha256 = build_cjk_token_set(tokenizer, len(tokenizer))
    if not cjk_ids:
        raise RuntimeError("CJK token set is empty; check tokenizer decode logic")

    empty_rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print(
        f"[score] Targets: T1={len(t1_ids)} toks, "
        f"T2={len(cjk_ids)} CJK toks (sha256={cjk_sha256[:12]}...), "
        f"T3={len(t3_ids)} toks",
        flush=True,
    )

    # Read pool table metadata
    pool_tbl = pq.read_table(pool_parquet, columns=["prompt_idx", "prompt_id", "text"])
    total_pool = pool_tbl.num_rows
    n_target_prompts = min(total_pool, max_prompts) if max_prompts is not None else total_pool

    manifest = _load_manifest(manifest_path)
    manifest["model"] = model_meta
    manifest["targets"] = {
        "T1": {"name": specs["T1"].name, "text": t1_text, "token_ids": t1_ids},
        "T2": {
            "name": specs["T2"].name,
            "kind": specs["T2"].kind,
            "n_vocab_tokens": len(cjk_ids),
            "token_set_sha256": cjk_sha256,
        },
        "T3": {"name": specs["T3"].name, "text": t3_text, "token_ids": t3_ids},
        "rendered_empty_chat_template": str(empty_rendered),
        "rendered_empty_chat_template_hex": str(empty_rendered).encode("utf-8").hex(),
    }

    # 4. Calibrate bf16 vs fp32 floor on first 1,000 prompts (if not already recorded in manifest)
    cal_n = min(1000, n_target_prompts)
    if "calibration" not in manifest or calibrate_only:
        print(f"[score] Running bf16 vs fp32 floor calibration on {cal_n} prompts...", flush=True)
        cal_texts = pool_tbl["text"].slice(0, cal_n).to_pylist()
        cal_ids = render_prompts_to_ids(tokenizer, cal_texts)

        # Load fp32
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model_fp32: Any = AutoModelForCausalLM.from_pretrained(str(local_dir), dtype=torch.float32)
        model_fp32 = model_fp32.to(device)
        model_fp32.eval()
        fp32_t1, fp32_t2, fp32_t3, _ = score_prompts_t1_t2_t3(
            model_fp32, cal_ids, t1_ids, t3_ids, cjk_ids, pad_id, device, batch_max_tokens=8192
        )
        del model_fp32
        torch.cuda.empty_cache()

        # Load bf16 and benchmark throughput + peak VRAM
        torch.cuda.reset_peak_memory_stats(device)
        model_bf16: Any = AutoModelForCausalLM.from_pretrained(
            str(local_dir), dtype=torch.bfloat16
        )
        model_bf16 = model_bf16.to(device)
        model_bf16.eval()
        # Warmup 32 prompts
        _ = score_prompts_t1_t2_t3(
            model_bf16,
            cal_ids[:32],
            t1_ids,
            t3_ids,
            cjk_ids,
            pad_id,
            device,
            batch_max_tokens=batch_max_tokens,
        )
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t_start = time.perf_counter()
        bf16_t1, bf16_t2, bf16_t3, cal_tokens = score_prompts_t1_t2_t3(
            model_bf16,
            cal_ids,
            t1_ids,
            t3_ids,
            cjk_ids,
            pad_id,
            device,
            batch_max_tokens=batch_max_tokens,
        )
        torch.cuda.synchronize(device)
        cal_dt = time.perf_counter() - t_start
        peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

        diff_t1 = float(np.max(np.abs(bf16_t1 - fp32_t1)))
        diff_t2 = float(np.max(np.abs(bf16_t2 - fp32_t2)))
        diff_t3 = float(np.max(np.abs(bf16_t3 - fp32_t3)))
        floor_max = max(diff_t1, diff_t2, diff_t3)
        prompts_per_s = cal_n / cal_dt
        t_bar = cal_tokens / float(cal_n)
        # Achieved utilization u = (tokens/s * 2 * N_ne) / 71e12 (N_ne = 0.44B for Qwen3-0.6B)
        n_ne_06b = 0.44e9
        achieved_u = ((cal_tokens / cal_dt) * 2.0 * n_ne_06b) / 71e12
        eta_full_h = (total_pool / prompts_per_s) / 3600.0
        eta_1m_h = (1_000_000 / prompts_per_s) / 3600.0

        cal_meta = {
            "n_prompts": cal_n,
            "bf16_vs_fp32_max_abs_logp_T1": diff_t1,
            "bf16_vs_fp32_max_abs_logp_T2": diff_t2,
            "bf16_vs_fp32_max_abs_logp_T3": diff_t3,
            "bf16_floor_max_abs_logp": floor_max,
            "bf16_vs_fp32_median_abs_logp_T1": float(np.median(np.abs(bf16_t1 - fp32_t1))),
            "bf16_vs_fp32_median_abs_logp_T2": float(np.median(np.abs(bf16_t2 - fp32_t2))),
            "bf16_vs_fp32_median_abs_logp_T3": float(np.median(np.abs(bf16_t3 - fp32_t3))),
            "prompts_per_sec": prompts_per_s,
            "t_bar_tokens_per_prompt": t_bar,
            "achieved_utilization_vs_71tflops": achieved_u,
            "peak_vram_mib": peak_vram_mib,
            "eta_pool_hours": eta_full_h,
            "eta_1m_hours": eta_1m_h,
            "batch_max_tokens": batch_max_tokens,
        }
        manifest["calibration"] = cal_meta
        _save_manifest(manifest_path, manifest)

        print(
            f"[score] Calibration ({cal_n} prompts): {prompts_per_s:.1f} prompts/s | "
            f"t_bar={t_bar:.1f} | u={achieved_u:.3f} | VRAM={peak_vram_mib:.0f} MiB | "
            f"bf16 floor={floor_max:.5f} (T1={diff_t1:.5f}, T2={diff_t2:.5f}, T3={diff_t3:.5f}) | "
            f"ETA(P={total_pool:,})={eta_full_h:.2f}h, ETA(1M)={eta_1m_h:.2f}h",
            flush=True,
        )
    else:
        model_bf16 = AutoModelForCausalLM.from_pretrained(str(local_dir), dtype=torch.bfloat16)
        model_bf16 = model_bf16.to(device)
        model_bf16.eval()

    _save_manifest(manifest_path, manifest)

    if calibrate_only:
        return manifest

    # 5. Checkpointed chunk scoring
    out_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = math.ceil(n_target_prompts / chunk_size)
    t_run_start = time.perf_counter()
    scored_this_run = 0

    for c_idx in range(n_chunks):
        start = c_idx * chunk_size
        end = min(n_target_prompts, start + chunk_size)
        expected_rows = end - start
        chunk_path = out_dir / f"chunk_{c_idx:05d}.parquet"

        if chunk_path.exists():
            try:
                existing_rows = pq.ParquetFile(chunk_path).metadata.num_rows
                if existing_rows == expected_rows:
                    continue
            except Exception:
                pass

        t_c0 = time.perf_counter()
        sub = pool_tbl.slice(start, expected_rows)
        p_indices = sub["prompt_idx"].to_numpy()
        p_ids = sub["prompt_id"].to_pylist()
        texts = sub["text"].to_pylist()

        prompt_tok_ids = render_prompts_to_ids(tokenizer, texts)
        t1_lp, t2_lp, t3_lp, _ = score_prompts_t1_t2_t3(
            model_bf16,
            prompt_tok_ids,
            t1_ids,
            t3_ids,
            cjk_ids,
            pad_id,
            device,
            batch_max_tokens=batch_max_tokens,
        )

        chunk_tbl = pa.table(
            {
                "prompt_idx": pa.array(p_indices, type=pa.int64()),
                "prompt_id": pa.array(p_ids, type=pa.string()),
                "t1_logp": pa.array(t1_lp, type=pa.float64()),
                "t2_logp": pa.array(t2_lp, type=pa.float64()),
                "t3_logp": pa.array(t3_lp, type=pa.float64()),
                "t1_psi": pa.array(np.asarray(logp_to_psi(t1_lp), dtype=np.float64)),
                "t2_psi": pa.array(np.asarray(logp_to_psi(t2_lp), dtype=np.float64)),
                "t3_psi": pa.array(np.asarray(logp_to_psi(t3_lp), dtype=np.float64)),
            }
        )
        tmp_chunk = chunk_path.with_suffix(".parquet.tmp")
        pq.write_table(chunk_tbl, tmp_chunk, compression="zstd")
        tmp_chunk.replace(chunk_path)

        scored_this_run += expected_rows
        dt_c = time.perf_counter() - t_c0
        elapsed = time.perf_counter() - t_run_start
        rate = scored_this_run / max(elapsed, 1e-6)
        rem_prompts = n_target_prompts - end
        eta_min = (rem_prompts / rate) / 60.0 if rate > 0 else 0.0
        print(
            f"[score] chunk {c_idx + 1}/{n_chunks} ({end:,}/{n_target_prompts:,}) "
            f"{expected_rows / dt_c:.1f} p/s (avg {rate:.1f} p/s) | ETA {eta_min:.1f} min",
            flush=True,
        )

    # Record score summary in manifest
    summary = summarize_scores(out_dir)
    manifest["scores_summary"] = summary
    _save_manifest(manifest_path, manifest)
    return manifest


def load_scored_pools(
    scores_dir: Path,
    dataset_label: str = "qwen3-0.6b",
) -> dict[tuple[str, str], NDArray[np.float64]]:
    """Load all checkpointed score chunks and return sorted psi pools for T1, T2, T3."""
    chunk_files = sorted(scores_dir.glob("chunk_*.parquet"))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk_*.parquet files found in {scores_dir}")

    t1_parts, t2_parts, t3_parts = [], [], []
    for cf in chunk_files:
        tbl = pq.read_table(cf, columns=["t1_psi", "t2_psi", "t3_psi"])
        t1_parts.append(tbl["t1_psi"].to_numpy())
        t2_parts.append(tbl["t2_psi"].to_numpy())
        t3_parts.append(tbl["t3_psi"].to_numpy())

    pools = {
        (dataset_label, "T1"): np.sort(np.concatenate(t1_parts).astype(np.float64)),
        (dataset_label, "T2"): np.sort(np.concatenate(t2_parts).astype(np.float64)),
        (dataset_label, "T3"): np.sort(np.concatenate(t3_parts).astype(np.float64)),
    }
    return pools


def summarize_scores(scores_dir: Path) -> dict[str, Any]:
    """Compute base rates and log10(p) tail quantiles (0.99, 0.999, 1-1/n, max) per target."""
    chunk_files = sorted(scores_dir.glob("chunk_*.parquet"))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk_*.parquet files found in {scores_dir}")

    inv_ln10 = 1.0 / math.log(10.0)
    cols = ["t1_logp", "t2_logp", "t3_logp"]
    arrays: dict[str, list[NDArray[np.float64]]] = {c: [] for c in cols}
    for cf in chunk_files:
        tbl = pq.read_table(cf, columns=cols)
        for c in cols:
            arrays[c].append(tbl[c].to_numpy())

    summary: dict[str, Any] = {"n_chunks": len(chunk_files)}
    for tid, col in [("T1", "t1_logp"), ("T2", "t2_logp"), ("T3", "t3_logp")]:
        lp = np.concatenate(arrays[col]).astype(np.float64)
        p_size = len(lp)
        summary["n_scored"] = p_size
        l10 = np.sort(lp * inv_ln10)
        p_vals = np.exp(np.maximum(lp, -745.0))

        def q_at(prob: float, arr: NDArray[np.float64] = l10, size: int = p_size) -> float:
            idx = min(size - 1, max(0, int(math.ceil(prob * size)) - 1))
            return float(arr[idx])

        n_cap = p_size // 20
        q_ns = {}
        for n_val in (10_000, 30_000, 50_000):
            n_eff = min(n_val, n_cap)
            if n_eff >= 100:
                idx = max(0, min(p_size - 1, p_size - (p_size // n_eff) - 1))
                q_ns[str(n_eff)] = float(l10[idx])

        summary[tid] = {
            "mean_p": float(np.mean(p_vals)),
            "frac_p_gt_1e-4": float(np.mean(l10 > -4.0)),
            "frac_p_gt_1e-2": float(np.mean(l10 > -2.0)),
            "log10p_median": float(np.median(l10)),
            "log10p_q99": q_at(0.99),
            "log10p_q999": q_at(0.999),
            "log10p_q_1_minus_1_over_n": q_ns,
            "log10p_max": float(l10[-1]),
            "max_p": float(math.exp(max(float(np.max(lp)), -745.0))),
        }
    return summary
