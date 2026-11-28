"""Lightweight helpers shared by distributed training examples."""

from __future__ import annotations

import hashlib
import os

from core.common.device_utils import resolve_local_rank
import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

# Modern, lighter causal LM for training demos (open weights).
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
MRPC_DATASET_ID = "nyu-mll/glue"
MRPC_DATASET_CONFIG = "mrpc"
MRPC_DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
MRPC_LOCAL_DATA_DIR_ENV = "AISP_TRAINING_MRPC_DATA_DIR"
_MRPC_LOCAL_FILES = {
    "train": (
        "train-00000-of-00001.parquet",
        "61fd41301e0e244b0420c4350a170c8e7cf64740335fc875a4af2d79af0df0af",
    ),
    "validation": (
        "validation-00000-of-00001.parquet",
        "33c007dbf5bfa8463d87a13e6226df8c0fcf2596c2cd39d0f3bb79754e00f50f",
    ),
    "test": (
        "test-00000-of-00001.parquet",
        "a623ed1cbdf445b11f8e249acbf649d7d3a5ee58c918554c40cbd8307e488693",
    ),
}


def _ensure_writable_hf_cache() -> str:
    """Return a writable Hugging Face cache root and export HF_* env vars.

    Some benchmark hosts have a non-writable shared `~/.cache/huggingface`.
    We fall back to a repo-local cache to avoid hard torchrun failures.
    """
    candidates = []
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]))
    candidates.append(Path.home() / ".cache" / "huggingface")
    candidates.append(Path(__file__).resolve().parents[1] / ".hf_cache")

    last_error: Exception | None = None
    for root in candidates:
        try:
            root.mkdir(parents=True, exist_ok=True)
            if os.access(root, os.W_OK):
                hub_dir = root / "hub"
                hub_dir.mkdir(parents=True, exist_ok=True)
                os.environ["HF_HOME"] = str(root)
                os.environ.setdefault("HF_HUB_CACHE", str(hub_dir))
                return str(root)
        except Exception as exc:  # pragma: no cover - defensive fallback
            last_error = exc
            continue

    raise RuntimeError(
        "Unable to initialize a writable Hugging Face cache directory"
    ) from last_error


def build_text_model(model_id: str = MODEL_NAME, dtype: torch.dtype = torch.bfloat16):
    """Return a small causal LM we can shard/replicate (eager attention)."""
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("build_text_model() requires the `transformers` package") from exc
    cache_dir = _ensure_writable_hf_cache()
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation="eager",
        cache_dir=cache_dir,
    )


def build_text_model_flash(model_id: str = MODEL_NAME, dtype: torch.dtype = torch.bfloat16):
    """Return a small causal LM using flash attention (requires compatible kernels)."""
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("build_text_model_flash() requires the `transformers` package") from exc
    cache_dir = _ensure_writable_hf_cache()
    return AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation="flash_attention_2",
        cache_dir=cache_dir,
    )


def build_smol_model(model_id: str = MODEL_NAME, dtype: torch.dtype = torch.bfloat16):
    """Alias for ZeRO demos; kept for backward compatibility."""
    return build_text_model(model_id=model_id, dtype=dtype)


def build_smol_model_flash(model_id: str = MODEL_NAME, dtype: torch.dtype = torch.bfloat16):
    """Alias for ZeRO demos using flash attention."""
    return build_text_model_flash(model_id=model_id, dtype=dtype)


def build_tokenizer(model_id: str = MODEL_NAME):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("build_tokenizer() requires the `transformers` package") from exc
    cache_dir = _ensure_writable_hf_cache()
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_smol_tokenizer(model_id: str = MODEL_NAME):
    """Alias for ZeRO demos; kept for backward compatibility."""
    return build_tokenizer(model_id=model_id)


def set_seed(seed: int = 1337) -> None:
    """Force determinism across python/torch/cuda for fair perf comparisons."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def initialize_comparison_seed(
    requested_seed: int | None,
    *,
    direct_fallback: int = 1337,
) -> int:
    """Select one seed for direct pairs without overriding a harness seed."""

    from labs.train_distributed.training_utils.child_result import (
        child_result_requested,
    )

    if requested_seed is not None:
        active_seed = int(requested_seed)
    elif child_result_requested():
        active_seed = int(torch.initial_seed())
    else:
        active_seed = int(direct_fallback)
    set_seed(active_seed)
    return active_seed


def configure_training_matmul_policy() -> None:
    """Enable the shared matmul policy used by the DDP demos."""
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except AttributeError:
        pass


class cache_mesh:
    """Small decorator to reuse the last device mesh/process group when handy."""

    def __init__(self, func: Callable):
        self.func = func
        self._mesh = None

    def __call__(self, key, dm: dist.device_mesh.DeviceMesh | None = None):
        mesh = self._mesh if dm is None else dm
        return self.func(key, mesh)

    def register_mesh(self, mesh: dist.device_mesh.DeviceMesh):
        self._mesh = mesh
        return self


@cache_mesh
def get(key, dm: dist.device_mesh.DeviceMesh | None = None):
    """Convenience lookup for rank/world size with optional device mesh."""
    pg = dm.get_group() if dm else None

    if key == "ws":
        return dist.get_world_size(pg)
    if key in {"rank", "grank"}:
        return dist.get_rank(pg)
    if key == "pg":
        return pg
    if key == "lrank":
        return dm.get_local_rank() if dm else resolve_local_rank()
    raise ValueError(f"Invalid string: {key}")


def _local_mrpc_data_files() -> dict[str, str] | None:
    """Resolve an explicitly staged copy of the pinned MRPC Parquet files."""

    value = os.environ.get(MRPC_LOCAL_DATA_DIR_ENV)
    if value is None:
        return None
    root = Path(value)
    if not root.is_dir() or root.is_symlink():
        raise RuntimeError(
            f"{MRPC_LOCAL_DATA_DIR_ENV} must name a regular directory, got {root}"
        )
    result: dict[str, str] = {}
    for split, (filename, expected_sha256) in _MRPC_LOCAL_FILES.items():
        path = root / filename
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(
                f"Pinned MRPC {split} data must be a regular file at {path}"
            )
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        observed_sha256 = digest.hexdigest()
        if observed_sha256 != expected_sha256:
            raise RuntimeError(
                f"Pinned MRPC {split} checksum differs at {path}: "
                f"{observed_sha256} != {expected_sha256}"
            )
        result[split] = str(path)
    return result


def _load_mrpc_dataset(load_dataset):
    local_data_files = _local_mrpc_data_files()
    cache_dir = os.environ.get("HF_DATASETS_CACHE")
    if local_data_files is not None:
        dataset = load_dataset(
            "parquet",
            data_files=local_data_files,
            cache_dir=cache_dir,
        )
        source = f"local-parquet:{Path(next(iter(local_data_files.values()))).parent}"
    else:
        dataset = load_dataset(
            MRPC_DATASET_ID,
            MRPC_DATASET_CONFIG,
            revision=MRPC_DATASET_REVISION,
            cache_dir=cache_dir,
        )
        source = f"hub:{MRPC_DATASET_ID}@{MRPC_DATASET_REVISION}"
    print(f"[train_distributed] loaded pinned MRPC dataset source={source}", flush=True)
    return dataset


def get_dataset(*, tokenizer=None):
    """Tokenize a tiny MRPC slice, reusing a caller-owned tokenizer when supplied."""
    if tokenizer is None:
        tokenizer = build_tokenizer()
    try:
        from datasets import load_dataset
        load_err = None
    except ImportError as exc:
        load_dataset = None
        load_err = exc

    def _build_synthetic_dataset():
        # Keep distributed training labs runnable without external dataset pulls.
        # The training examples overwrite `labels` with next-token targets, so
        # only token ids + attention mask are required here.
        try:
            vocab_size = int(getattr(tokenizer, "vocab_size", 0) or len(tokenizer))
        except Exception:
            vocab_size = 32000
        if vocab_size <= 0:
            vocab_size = 32000

        seq_len = 128
        num_train = 2048
        rng = random.Random(0)

        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None:
            eos_id = int(eos_id)

        def _sample_tokens() -> dict:
            ids = [rng.randrange(vocab_size) for _ in range(seq_len)]
            if eos_id is not None:
                ids[-1] = eos_id
            return {"input_ids": ids, "attention_mask": [1] * seq_len}

        return {"train": [_sample_tokens() for _ in range(num_train)]}

    if load_dataset is None:
        print(
            "[train_distributed] WARNING: datasets package unavailable; "
            f"falling back to synthetic dataset ({load_err}).",
            flush=True,
        )
        return _build_synthetic_dataset()

    try:
        dataset = _load_mrpc_dataset(load_dataset)
    except Exception as exc:
        if os.environ.get(MRPC_LOCAL_DATA_DIR_ENV) is not None:
            raise RuntimeError("Failed to load the explicitly staged pinned MRPC dataset") from exc
        print(
            "[train_distributed] WARNING: failed to load GLUE/MRPC from Hugging Face; "
            f"falling back to synthetic dataset ({exc}).",
            flush=True,
        )
        return _build_synthetic_dataset()

    def tokenize_func(examples):
        return tokenizer(
            examples["sentence1"],
            examples["sentence2"],
            truncation=True,
            padding=True,
        )

    dataset = dataset.map(
        tokenize_func, batched=True, remove_columns=["idx", "sentence1", "sentence2"]
    )
    dataset = dataset.rename_columns({"label": "labels"})
    return dataset


def _sequence_length(value) -> int | None:
    if isinstance(value, str | bytes | dict):
        return None
    if isinstance(value, torch.Tensor | np.ndarray) and value.ndim == 0:
        return None
    try:
        return len(value)
    except TypeError:
        return None


def _select_token_positions(value, positions: list[int]):
    if isinstance(value, torch.Tensor):
        return value[positions]
    if isinstance(value, np.ndarray):
        return value[positions]
    if isinstance(value, tuple):
        return tuple(value[index] for index in positions)
    return [value[index] for index in positions]


def _truncate_fixed_length_feature(feature, max_length: int, truncation_side: str):
    """Remove existing padding and truncate every token-aligned feature together."""
    truncated = dict(feature)
    input_ids = feature.get("input_ids")
    input_length = _sequence_length(input_ids)
    if input_length is None:
        return truncated

    attention_mask = feature.get("attention_mask")
    if attention_mask is None:
        token_positions = list(range(input_length))
    else:
        mask_length = _sequence_length(attention_mask)
        if mask_length != input_length:
            raise ValueError(
                "input_ids and attention_mask must have identical lengths before collation"
            )
        mask_values = (
            attention_mask.tolist() if hasattr(attention_mask, "tolist") else attention_mask
        )
        if any(value not in (0, 1, False, True) for value in mask_values):
            raise ValueError("attention_mask must contain only zero/one values")
        token_positions = [index for index, value in enumerate(mask_values) if bool(value)]

    if len(token_positions) > max_length:
        token_positions = (
            token_positions[-max_length:]
            if truncation_side == "left"
            else token_positions[:max_length]
        )

    for key, value in feature.items():
        if _sequence_length(value) == input_length:
            truncated[key] = _select_token_positions(value, token_positions)
    return truncated


def make_collate_fn(tokenizer, max_length: int | None = None):
    """Build a tokenizer collator, truncating fixed-length batches before padding.

    Pretokenized datasets may already contain padding beyond ``max_length``.
    Attention-mask-aware depadding preserves real tokens before applying the
    tokenizer's truncation side. The tokenizer still controls padding side and
    rounds the padded length to the existing multiple of eight.
    """
    if max_length is not None and (type(max_length) is not int or max_length <= 0):
        raise ValueError("max_length must be a positive integer or None")

    def collate(batch):
        features = batch
        if max_length is not None:
            truncation_side = getattr(tokenizer, "truncation_side", "right")
            if truncation_side not in {"left", "right"}:
                raise ValueError("tokenizer.truncation_side must be 'left' or 'right'")
            features = [
                _truncate_fixed_length_feature(feature, max_length, truncation_side)
                for feature in batch
            ]
        return tokenizer.pad(
            features,
            padding="max_length" if max_length is not None else "longest",
            max_length=max_length,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )

    return collate


def make_causal_lm_labels(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Clone token ids as causal-LM targets while excluding padded positions."""
    if input_ids.shape != attention_mask.shape:
        raise ValueError(
            "input_ids and attention_mask must have identical shapes for causal-LM labels"
        )
    labels = input_ids.clone()
    labels.masked_fill_(attention_mask == 0, -100)
    return labels


def build_dataloader(
    dataset,
    tokenizer,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    num_workers: int = 2,
    prefetch_factor: int | None = 2,
    pin_memory: bool = True,
    distributed: bool = False,
    max_length: int | None = None,
    seed: int | None = None,
):
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("DataLoader seed must be an integer or None")
    sampler = None
    if distributed:
        sampler_kwargs = {"shuffle": shuffle}
        if seed is not None:
            sampler_kwargs["seed"] = seed
        sampler = DistributedSampler(dataset, **sampler_kwargs)
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=num_workers > 0,
        generator=generator,
        collate_fn=make_collate_fn(tokenizer, max_length=max_length),
    )


def is_namedtuple(data):
    """Heuristic check for namedtuple-like objects."""
    return (
        isinstance(data, tuple)
        and hasattr(data, "_asdict")
        and hasattr(data, "_fields")
    )


def honor_type(obj, generator):
    """Cast a generator output back to the input container type."""
    if is_namedtuple(obj):
        return type(obj)(*list(generator))
    return type(obj)(generator)


def is_torch_tensor(tensor):
    return isinstance(tensor, torch.Tensor)


def recursively_apply(
    func, data, *args, test_type=is_torch_tensor, error_on_other_type=False, **kwargs
):
    """Recursively apply fn to tensors inside nested structures."""
    if isinstance(data, (tuple, list)):
        return honor_type(
            data,
            (
                recursively_apply(
                    func,
                    o,
                    *args,
                    test_type=test_type,
                    error_on_other_type=error_on_other_type,
                    **kwargs,
                )
                for o in data
            ),
        )

    if isinstance(data, dict):
        return {
            k: recursively_apply(
                func,
                v,
                *args,
                test_type=test_type,
                error_on_other_type=error_on_other_type,
                **kwargs,
            )
            for k, v in data.items()
        }

    if test_type(data):
        return func(data, *args, **kwargs)

    if error_on_other_type:
        raise TypeError(
            f"Unsupported type {type(data)} passed to {func.__name__}. "
            f"Only nested containers of {test_type.__name__} objects allowed."
        )

    return data


def gather(tensor: torch.Tensor, pg: dist.ProcessGroup = None):
    """All-gather tensors while preserving structure."""

    def _gather_one(tensor):
        if tensor.ndim == 0:
            tensor = tensor.clone()[None]
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()

        output_tensors = torch.empty(
            tensor.numel() * get("ws", pg), dtype=tensor.dtype, device=tensor.device
        )
        dist.all_gather(output_tensors, tensor, group=pg)
        return output_tensors.view(-1, *tensor.size()[1:])

    return recursively_apply(_gather_one, tensor, pg=pg, error_on_other_type=True)
