"""Shared prompt and output contracts for the vLLM V1 pair."""

from __future__ import annotations

from typing import Any

import torch

from core.benchmark.verification import InputSignature, PrecisionFlags, verification_input_seed


def _tokenized_requests(
    tokenizer: Any,
    batch_size: int,
    max_prompt_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    seed = verification_input_seed.get()
    themes = (
        "Once upon a time in a land far away, ",
        "The instructions for making fresh pasta say to ",
        "The calculator adds all of the following numbers: ",
        "At the northern observatory the sky appeared ",
        "The error message from the Python interpreter was ",
        "A traveler on the coast described the lighthouse: ",
        "The train station announcements included a warning about ",
    )
    prefix_text = themes[0] if seed is None else themes[seed % len(themes)]
    prefix = tokenizer.encode(prefix_text, add_special_tokens=False)
    suffixes = [
        tokenizer.encode(
            f"there was a {index if seed is None else index + int(seed)}.", add_special_tokens=False,
        )
        for index in range(batch_size)
    ]
    if not prefix or any(not suffix for suffix in suffixes):
        raise RuntimeError("Tokenizer returned empty token IDs for the prompt")
    prefix_len = max_prompt_len - max(map(len, suffixes))
    if prefix_len <= 0:
        raise RuntimeError("Suffix length exceeds max prompt length; reduce max_tokens or suffix text.")
    repeats = (prefix_len + len(prefix) - 1) // len(prefix)
    shared_prefix = (prefix * repeats)[:prefix_len]
    prompt_ids = torch.zeros((batch_size, max_prompt_len), dtype=torch.int64, device="cpu")
    prompt_lengths = torch.empty(batch_size, dtype=torch.int64, device="cpu")
    for index, suffix in enumerate(suffixes):
        ids = shared_prefix + suffix
        prompt_lengths[index] = len(ids)
        prompt_ids[index, : len(ids)] = torch.tensor(ids, dtype=torch.int64, device="cpu")
    return prompt_ids, prompt_lengths


def _engine_prompts(
    prompt_cls: type[Any], prompt_ids: torch.Tensor, prompt_lengths: torch.Tensor,
) -> list[Any]:
    return [
        prompt_cls(prompt_token_ids=row[:length].tolist())
        for row, length in zip(prompt_ids, prompt_lengths.tolist(), strict=True)
    ]


def _complete_token_output(responses: list[Any], batch_size: int, max_tokens: int) -> torch.Tensor:
    if len(responses) != batch_size:
        raise RuntimeError(f"vLLM returned {len(responses)} responses for {batch_size} prompts")
    tokens = torch.full((batch_size, max_tokens), -1, dtype=torch.int32, device="cpu")
    for index, response in enumerate(responses):
        if len(response.outputs) != 1:
            raise RuntimeError("vLLM must return one generated sequence per prompt")
        generated = response.outputs[0].token_ids
        if len(generated) > max_tokens:
            raise RuntimeError("vLLM returned more tokens than the request permits")
        tokens[index, : len(generated)] = torch.tensor(generated, dtype=torch.int32, device="cpu")
    return tokens


def _last_batch_cached_tokens(responses: list[Any]) -> int | None:
    counts = [getattr(response, "num_cached_tokens", None) for response in responses]
    if not counts or any(type(count) is not int or count < 0 for count in counts):
        return None
    return sum(counts)


def _complete_token_signature(batch_size: int, max_prompt_len: int, max_tokens: int) -> InputSignature:
    return InputSignature(
        shapes={
            "prompt_ids": (batch_size, max_prompt_len), "prompt_lengths": (batch_size,),
            "batch_size": (), "max_tokens": (), "max_model_len": (),
            "output": (batch_size, max_tokens),
        },
        dtypes={
            "prompt_ids": "int64", "prompt_lengths": "int64", "batch_size": "int64",
            "max_tokens": "int64", "max_model_len": "int64", "output": "int32",
        },
        batch_size=batch_size,
        parameter_count=0,
        precision_flags=PrecisionFlags(
            bf16=True,
            tf32=torch.cuda.is_available() and torch.backends.cuda.matmul.allow_tf32,
        ),
    )
