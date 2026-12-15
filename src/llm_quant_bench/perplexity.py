"""Lazy-loaded sliding-window perplexity evaluator."""

from __future__ import annotations

import math
from typing import Any


def calculate_perplexity(
    model: Any,
    tokenizer: Any,
    *,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_tokens: int = 5000,
    stride: int = 512,
) -> float:
    """Compute sliding-window perplexity on a Hugging Face text dataset."""
    try:
        import torch
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            'Perplexity evaluation requires [quant] dependencies. Install with: pip install "llm-quant-bench[quant]"'
        ) from exc

    if stride <= 0:
        raise ValueError("stride must be positive.")

    ds = load_dataset(dataset_name, dataset_config, split=split)
    text = "\n\n".join(ds["text"])
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    input_ids = encodings.input_ids.to(model.device)

    nlls = []
    prev_end = 0
    seq_len = int(input_ids.size(1))
    if seq_len < 2:
        raise ValueError("Tokenized evaluation text must contain at least 2 tokens.")

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + stride, seq_len)
        trg_len = end_loc - prev_end
        slice_start = max(0, end_loc - 2) if (end_loc - begin_loc) < 2 else begin_loc
        input_slice = input_ids[:, slice_start:end_loc]
        target_slice = input_slice.clone()
        target_slice[:, :-trg_len] = -100

        with torch.no_grad():
            loss = model(input_slice, labels=target_slice).loss
            nlls.append(loss * trg_len)
        prev_end = end_loc

        if end_loc >= seq_len:
            break

    return float(math.exp(torch.stack(nlls).sum().item() / prev_end))
