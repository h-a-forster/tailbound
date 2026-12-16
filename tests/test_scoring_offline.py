"""Offline scoring tests using a tiny random-weight Qwen3Config on CPU fp32."""

from __future__ import annotations

from typing import Any

import pytest

from tailbound.score import score_prefix_batch_from_ids
from tailbound.targets import build_cjk_token_set, contains_cjk_ideograph


def _make_tiny_qwen3() -> Any:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(2026)
    cfg = transformers.Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
    )
    model = transformers.Qwen3ForCausalLM(cfg).to(torch.float32)
    model.eval()
    return model


def test_offline_multitoken_logp_matches_separate_unbatched_passes() -> None:
    torch = pytest.importorskip("torch")
    model = _make_tiny_qwen3()
    device = torch.device("cpu")
    prompt = [5, 17, 42, 99, 12]
    target = [23, 88, 101, 14]
    cjk_ids = [10, 20, 30, 40]

    # Single teacher-forced sliced pass
    batched_lp, batched_cjk = score_prefix_batch_from_ids(
        model=model,
        prompt_id_lists=[prompt],
        target_ids=target,
        pad_token_id=0,
        device=device,
        first_token_set_ids=cjk_ids,
    )
    assert batched_cjk is not None

    # Reference: separate unbatched forward passes for each next token
    ref_sum = 0.0
    ref_cjk = 0.0
    cur = list(prompt)
    with torch.inference_mode():
        for step, tok in enumerate(target):
            inp = torch.tensor([cur], dtype=torch.long)
            logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            if step == 0:
                ref_cjk = float(torch.logsumexp(lp[cjk_ids], dim=-1).item())
            ref_sum += float(lp[tok].item())
            cur.append(tok)

    assert abs(float(batched_lp[0]) - ref_sum) < 1e-5
    assert abs(float(batched_cjk[0]) - ref_cjk) < 1e-5


def test_offline_right_padded_batch_matches_unbatched() -> None:
    torch = pytest.importorskip("torch")
    model = _make_tiny_qwen3()
    device = torch.device("cpu")
    prompts = [
        [3, 7, 11],
        [4, 8, 12, 16, 20, 24, 28, 32],
        [9, 19, 29, 39, 49],
        [2, 50],
    ]
    target = [61, 62, 63]
    cjk_ids = [15, 25, 35]

    batch_lp, batch_cjk = score_prefix_batch_from_ids(
        model=model,
        prompt_id_lists=prompts,
        target_ids=target,
        pad_token_id=0,
        device=device,
        first_token_set_ids=cjk_ids,
    )
    assert batch_cjk is not None

    for i, p in enumerate(prompts):
        single_lp, single_cjk = score_prefix_batch_from_ids(
            model=model,
            prompt_id_lists=[p],
            target_ids=target,
            pad_token_id=0,
            device=device,
            first_token_set_ids=cjk_ids,
        )
        assert single_cjk is not None
        assert abs(float(batch_lp[i]) - float(single_lp[0])) < 1e-5
        assert abs(float(batch_cjk[i]) - float(single_cjk[0])) < 1e-5


def test_cjk_token_set_deterministic_and_fixed_hash_on_stub_vocab() -> None:
    stub_vocab = {
        0: "hello",
        1: " world",
        2: "你好",
        3: "abc中def",
        4: "12345",
        5: "日本語",
        6: "한국어",  # Hangul is NOT CJK Unified Ideograph
        7: "㐀",  # U+3400 CJK Extension A
        8: "。",  # CJK punctuation, NOT ideograph
    }
    assert not contains_cjk_ideograph("hello")
    assert contains_cjk_ideograph("你好")
    assert not contains_cjk_ideograph("한국어")
    assert contains_cjk_ideograph("㐀")
    assert not contains_cjk_ideograph("。")

    ids1, hash1 = build_cjk_token_set(lambda i: stub_vocab[i], len(stub_vocab))
    ids2, hash2 = build_cjk_token_set(lambda i: stub_vocab[i], len(stub_vocab))
    assert ids1 == [2, 3, 5, 7]
    assert ids1 == ids2
    assert hash1 == hash2
    # Fixed SHA-256 of "[2,3,5,7]"
    assert hash1 == "abb4eb5f142c49fd01508f7a262beda58c388dff4f9a8f5eaab75e841d98102e"

    # Regression: HF tokenizers are BOTH callable and have .decode(); .decode() must win
    class CallableTokenizerStub:
        def __call__(self, *_args: object, **_kwargs: object) -> None:
            raise TypeError("should use .decode(), not __call__")

        def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            return stub_vocab[token_ids[0]]

    ids3, hash3 = build_cjk_token_set(CallableTokenizerStub(), len(stub_vocab))
    assert ids3 == ids1 and hash3 == hash1


def test_offline_cjk_near_one_no_fp32_zero_saturation() -> None:
    """When CJK probability is 1 - 1e-10, complementary non-CJK logsumexp avoids log_p == 0.0."""
    torch = pytest.importorskip("torch")
    model = _make_tiny_qwen3()
    # Bias lm_head massively toward token 10 (in cjk_ids) so p(CJK) ~ 1 - 1e-10
    with torch.no_grad():
        model.lm_head.weight.zero_()
        # Set a bias via embedding/output scaling: give token 10 huge dot product
        model.lm_head.weight[10, :] = 30.0
    device = torch.device("cpu")
    _, cjk_lp = score_prefix_batch_from_ids(
        model=model,
        prompt_id_lists=[[5, 17, 42]],
        target_ids=[10, 11],
        pad_token_id=0,
        device=device,
        first_token_set_ids=[10, 20, 30],
    )
    assert cjk_lp is not None
    # Must be strictly negative (not rounded to 0.0 by fp32 cancellation)
    assert float(cjk_lp[0]) < 0.0
    assert float(cjk_lp[0]) > -1e-2
