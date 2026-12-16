"""Streaming, disk-friendly WildChat prompt pool builder (English, deduped, 1 <= tokens <= 256)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PINNED_MODEL_ID = "Qwen/Qwen3-0.6B"
PINNED_MODEL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
PINNED_DATASET_ID = "allenai/WildChat-4.8M"
PINNED_DATASET_REV = "c827c6df8fcf008219ffaffa4d1dd77491099367"


def _load_manifest(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def build_wildchat_pool(
    out_parquet: Path,
    manifest_path: Path,
    model_id: str = PINNED_MODEL_ID,
    model_revision: str = PINNED_MODEL_REV,
    dataset_id: str = PINNED_DATASET_ID,
    dataset_revision: str = PINNED_DATASET_REV,
    max_prompts: int | None = None,
    max_tokens: int = 256,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Stream WildChat parquet shards one-by-one, filter English + 1<=tokens<=256, exact-text dedup.

    Never truncates prompts; deletes each temporary parquet shard immediately after filtering
    to keep peak disk footprint under ~300 MB. Never commits raw prompt text.
    """
    import gc
    import shutil
    import urllib.request

    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    api = HfApi()
    ds_info = api.dataset_info(dataset_id, revision=dataset_revision)
    actual_rev = ds_info.sha or dataset_revision
    card_data = ds_info.card_data
    licence = "ODC-BY"
    if card_data is not None and getattr(card_data, "license", None):
        lic_val = card_data.license
        if isinstance(lic_val, str):
            licence = lic_val
        elif lic_val is not None:
            licence = ",".join(str(x) for x in lic_val)

    # List parquet shards under data/
    files = api.list_repo_files(dataset_id, revision=actual_rev, repo_type="dataset")
    parquet_files = sorted(f for f in files if f.endswith(".parquet") and f.startswith("data/"))
    if not parquet_files:
        parquet_files = sorted(f for f in files if f.endswith(".parquet"))
    if not parquet_files:
        raise RuntimeError(f"No parquet shards found in {dataset_id}@{actual_rev}")

    print(
        f"[pool] Dataset {dataset_id}@{actual_rev} (licence={licence}): "
        f"{len(parquet_files)} parquet shards",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision, use_fast=True)

    # Record exact rendered chat template bytes (empty prompt check)
    empty_rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    if tmp_dir is None:
        tmp_dir = Path("tmp/wildchat_shards")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[bytes] = set()
    kept_ids: list[str] = []
    kept_texts: list[str] = []
    kept_ntoks: list[int] = []

    total_rows = 0
    english_rows = 0
    dedup_rows = 0
    t0 = time.perf_counter()

    for shard_idx, shard_rel in enumerate(parquet_files):
        if max_prompts is not None and len(kept_ids) >= max_prompts:
            break

        url = f"https://huggingface.co/datasets/{dataset_id}/resolve/{actual_rev}/{shard_rel}"
        local_shard = tmp_dir / "current_shard.parquet"
        pf = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tailbound/0.1.0"})
            for attempt in range(3):
                try:
                    with (
                        urllib.request.urlopen(req, timeout=180) as resp,
                        local_shard.open("wb") as fout,
                    ):
                        shutil.copyfileobj(resp, fout, length=1024 * 1024)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(3.0 * (attempt + 1))
            pf = pq.ParquetFile(local_shard)
            avail_cols = set(pf.schema_arrow.names)
            want_cols = [
                c
                for c in ("conversation", "language", "turn_identifier", "conversation_hash")
                if c in avail_cols
            ]
            if "conversation" not in want_cols or "language" not in want_cols:
                raise RuntimeError(f"Missing expected columns in {shard_rel}: {avail_cols}")

            for rg in range(pf.num_row_groups):
                if max_prompts is not None and len(kept_ids) >= max_prompts:
                    break
                tbl = pf.read_row_group(rg, columns=want_cols)
                n_rg = tbl.num_rows
                total_rows += n_rg

                langs = tbl["language"].to_pylist()
                convs = tbl["conversation"].to_pylist()
                if "turn_identifier" in want_cols:
                    tids = tbl["turn_identifier"].to_pylist()
                elif "conversation_hash" in want_cols:
                    tids = tbl["conversation_hash"].to_pylist()
                else:
                    tids = [None] * n_rg

                cand_ids: list[str] = []
                cand_texts: list[str] = []
                for i in range(n_rg):
                    if langs[i] != "English":
                        continue
                    english_rows += 1
                    conv = convs[i]
                    if not conv or not isinstance(conv, list):
                        continue
                    first = conv[0]
                    if not isinstance(first, dict):
                        continue
                    text = first.get("content")
                    if not isinstance(text, str) or not text:
                        continue

                    h = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    dedup_rows += 1

                    # Quick char-length pre-filter: > 4096 chars far exceeds 256 tokens;
                    # tokenize all <= 4096-char prompts accurately so none are dropped.
                    if len(text) > 4096:
                        continue

                    pid = str(tids[i]) if tids[i] is not None else f"row_{shard_idx}_{rg}_{i}"
                    cand_ids.append(pid)
                    cand_texts.append(text)

                # Batch-tokenize candidate prompts in chunks of 4096
                for b0 in range(0, len(cand_texts), 4096):
                    if max_prompts is not None and len(kept_ids) >= max_prompts:
                        break
                    batch_t = cand_texts[b0 : b0 + 4096]
                    batch_id = cand_ids[b0 : b0 + 4096]
                    enc = tokenizer(
                        batch_t,
                        add_special_tokens=False,
                        truncation=False,
                        return_attention_mask=False,
                    )
                    for pid, txt, ids_tok in zip(
                        batch_id, batch_t, enc["input_ids"], strict=True
                    ):
                        nt = len(ids_tok)
                        if 1 <= nt <= max_tokens:
                            kept_ids.append(pid)
                            kept_texts.append(txt)
                            kept_ntoks.append(nt)
                            if max_prompts is not None and len(kept_ids) >= max_prompts:
                                break
        finally:
            # Release PyArrow file handle on Windows before unlinking shard
            if pf is not None:
                pf.close()
                del pf
                gc.collect()
            if local_shard.exists():
                local_shard.unlink()

        if (
            shard_idx < 3
            or (shard_idx + 1) % 5 == 0
            or shard_idx + 1 == len(parquet_files)
            or (max_prompts is not None and len(kept_ids) >= max_prompts)
        ):
            dt = time.perf_counter() - t0
            print(
                f"[pool] shard {shard_idx + 1}/{len(parquet_files)} | scanned={total_rows:,} "
                f"eng={english_rows:,} dedup={dedup_rows:,} kept={len(kept_ids):,} ({dt:.1f}s)",
                flush=True,
            )

    p_size = len(kept_ids)
    if p_size == 0:
        raise RuntimeError("Filtered pool is empty")

    # Sort deterministically by prompt_id (tie-break by order) and compute sorted id SHA-256
    order = sorted(range(p_size), key=lambda idx: (kept_ids[idx], idx))
    sorted_ids = [kept_ids[i] for i in order]
    sorted_texts = [kept_texts[i] for i in order]
    sorted_ntoks = [kept_ntoks[i] for i in order]

    h_ids = hashlib.sha256()
    for pid in sorted_ids:
        h_ids.update(pid.encode("utf-8"))
        h_ids.update(b"\n")
    sorted_ids_sha256 = h_ids.hexdigest()

    # Write pool.parquet atomically
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "prompt_idx": pa.array(np.arange(p_size, dtype=np.int64)),
            "prompt_id": pa.array(sorted_ids, type=pa.string()),
            "text": pa.array(sorted_texts, type=pa.string()),
            "n_tokens": pa.array(np.array(sorted_ntoks, dtype=np.int32)),
        }
    )
    tmp_out = out_parquet.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_out, compression="zstd")
    tmp_out.replace(out_parquet)

    # Length histogram (bins of width 16 up to max_tokens)
    ntoks_arr = np.array(sorted_ntoks, dtype=np.int32)
    edges = list(range(0, max_tokens + 16, 16))
    hist_counts, _ = np.histogram(ntoks_arr, bins=edges)
    length_hist = {
        f"{edges[i] + 1}-{edges[i + 1]}": int(hist_counts[i]) for i in range(len(hist_counts))
    }

    pool_meta = {
        "dataset_id": dataset_id,
        "dataset_revision": actual_rev,
        "licence": licence,
        "attribution": "Zhao et al. (2024), WildChat (ODC-BY)",
        "pool_size": p_size,
        "total_rows_scanned": total_rows,
        "english_rows": english_rows,
        "dedup_rows": dedup_rows,
        "max_tokens_filter": max_tokens,
        "truncated": False,
        "mean_prompt_tokens": float(np.mean(ntoks_arr)),
        "median_prompt_tokens": float(np.median(ntoks_arr)),
        "p95_prompt_tokens": float(np.percentile(ntoks_arr, 95)),
        "length_histogram": length_hist,
        "sorted_ids_sha256": sorted_ids_sha256,
        "rendered_empty_chat_template": str(empty_rendered),
        "rendered_empty_chat_template_hex": str(empty_rendered).encode("utf-8").hex(),
        "capped_max_n": p_size // 20,
    }

    manifest = _load_manifest(manifest_path)
    manifest["pool"] = pool_meta
    _save_manifest(manifest_path, manifest)

    if p_size < 1_000_000:
        print(
            f"[pool] NOTE: P = {p_size:,} < 1,000,000; "
            f"study will cap n <= P/20 = {p_size // 20:,}.",
            flush=True,
        )
    print(
        f"[pool] Wrote {out_parquet} (P={p_size:,}, "
        f"mean_toks={pool_meta['mean_prompt_tokens']:.1f}, "
        f"ids_sha256={sorted_ids_sha256[:16]}...)",
        flush=True,
    )
    return pool_meta
