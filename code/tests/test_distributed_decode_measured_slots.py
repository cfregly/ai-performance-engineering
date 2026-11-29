from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import pytest
import torch

from ch15 import baseline_disaggregated_inference_multigpu as ch15
from ch17 import prefill_decode_disagg_multigpu_common as ch17


@dataclass
class _CPUReceiver:
    receives_per_iteration: int
    fault: str | None = None
    calls: int = 0

    def recv(self, tensor: torch.Tensor, *_args, **_kwargs) -> None:
        iteration, slot = divmod(self.calls, self.receives_per_iteration)
        self.calls += 1
        is_final_pair = slot >= self.receives_per_iteration - 2
        kind = "KV" if slot % 2 == 0 else "seed"
        value = 1 if tensor.dtype == torch.long else 0.25
        if iteration == 1 and is_final_pair and kind == self.fault:
            # Leave the last element untouched. All preceding elements can look valid.
            tensor.flatten()[:-1].fill_(value)
        elif iteration != 1 or not is_final_pair or self.fault != "no KV" or kind != "KV":
            tensor.fill_(value)

    def batch_recv(self, operations) -> list:
        for tensor, peer in operations:
            self.recv(tensor, peer)
        return []


def _replace_transport(
    monkeypatch: pytest.MonkeyPatch,
    worker,
    receiver: _CPUReceiver,
    *,
    rank: int = 1,
    world_size: int = 2,
) -> None:
    monkeypatch.setattr(worker, "_init_distributed", lambda: (rank, world_size, torch.device("cpu")))
    monkeypatch.setattr(worker, "nvtx_range", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: world_size)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_kwargs: object())
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.distributed, "new_group", lambda **_kwargs: object())
    monkeypatch.setattr(torch.distributed, "barrier", lambda **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", lambda: None)
    monkeypatch.setattr(torch.distributed, "recv", receiver.recv)
    monkeypatch.setattr(torch.distributed, "P2POp", lambda _op, tensor, peer, **_kwargs: (tensor, peer))
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", receiver.batch_recv)


@pytest.mark.parametrize("overlap", [False, True], ids=["serial", "overlap"])
@pytest.mark.parametrize("fault", [None, "no KV", "KV", "seed", "output"])
def test_ch15_timed_decode_checks_each_request_slot(
    monkeypatch: pytest.MonkeyPatch,
    overlap: bool,
    fault: str | None,
) -> None:
    cfg = ch15.DisaggConfig(
        vocab_size=8,
        hidden_size=4,
        ffn_size=8,
        num_experts=2,
        top_k=1,
        batch_size=2,
        requests_per_rank=3,
        context_window=2,
        decode_tokens=1,
        dtype=torch.float32,
    )
    receiver = _CPUReceiver(receives_per_iteration=cfg.requests_per_rank * 2, fault=fault)
    _replace_transport(monkeypatch, ch15, receiver)
    monkeypatch.setattr(ch15, "_share_prefill_weights", lambda *_args, **_kwargs: None)
    monkeypatch.setenv(ch15.TORCHRUN_LAUNCH_WALL_NS_ENV, "1")
    receipts = []
    monkeypatch.setattr(ch15, "_write_torchrun_rank_result", lambda *_args, **kw: receipts.append(kw))
    pack = ch15._write_decode_verification_output
    packed = 0

    def write_output(output: torch.Tensor, *args) -> torch.Tensor:
        nonlocal packed
        packed += 1
        if fault == "output" and packed == 2 * cfg.requests_per_rank:
            return output
        return pack(output, *args)

    monkeypatch.setattr(ch15, "_write_decode_verification_output", write_output)
    if fault == "seed":
        # Keep this fault from aborting in the embedding lookup before the receive audit runs.
        decode = ch15.SimpleMoEGPT.decode

        def decode_without_invalid_index(model, tokens, *args, **kwargs):
            return decode(model, tokens.clamp_min(0), *args, **kwargs)

        monkeypatch.setattr(ch15.SimpleMoEGPT, "decode", decode_without_invalid_index)
    kwargs = dict(overlap=overlap, label="baseline_cpu_decode", iters=2, warmup=1, profile_nvtx_range="cpu_decode", seed=17)
    if fault is None:
        ch15._run_torchrun_worker(cfg, **kwargs)
        assert receiver.calls == 3 * receiver.receives_per_iteration
        assert receipts[0]["output"].shape == (cfg.batch_size * cfg.requests_per_rank, cfg.hidden_size + 1)
        assert torch.isfinite(receipts[0]["output"]).all()
    else:
        slot = {"output": "decode output slot", "seed": "seed receive slot"}.get(fault, "KV receive slot")
        with pytest.raises(RuntimeError, match=rf"sample 1.*{slot}"):
            ch15._run_torchrun_worker(cfg, **kwargs)
        assert receiver.calls == 2 * receiver.receives_per_iteration
        assert receipts == []


@pytest.mark.parametrize("mode", list(ch17.HandoffMode))
@pytest.mark.parametrize("fault", [None, "no KV", "KV", "seed", "output", "idle", "multi_source"])
def test_ch17_timed_decode_checks_each_assigned_slot(
    monkeypatch: pytest.MonkeyPatch,
    mode: ch17.HandoffMode,
    fault: str | None,
) -> None:
    cfg = ch17.PrefillDecodeConfig(
        hidden_size=4,
        num_layers=1,
        batch_size=2,
        requests_per_rank=3,
        context_window=2,
        decode_tokens=1,
        transfer_group=2,
        dtype=torch.float32,
    )
    transfer_slots = {
        ch17.HandoffMode.OVERLAP: 2,
        ch17.HandoffMode.BATCHED: 1,
        ch17.HandoffMode.SERIAL: cfg.requests_per_rank,
    }[mode]
    sources = 2 if fault == "multi_source" else 1
    receiver = _CPUReceiver(receives_per_iteration=transfer_slots * 2 * sources, fault=fault)
    idle = fault == "idle"
    large_split = idle or sources == 2
    _replace_transport(monkeypatch, ch17, receiver, rank=2 if large_split else 1, world_size=3 if large_split else 2)
    monkeypatch.setenv(ch17.PREFILL_DECODE_LAUNCH_WALL_NS_ENV, "1")
    receipts = []
    monkeypatch.setattr(ch17, "write_prefill_decode_child_result", lambda **kw: receipts.append(kw))
    actual_decode = ch17.TinyPrefillDecode.decode
    decoded = []

    def decode(model, *args) -> torch.Tensor:
        if fault == "output" and len(decoded) == 2 * transfer_slots - 1:
            return decoded[transfer_slots - 1]
        result = actual_decode(model, *args)
        decoded.append(result)
        return result

    monkeypatch.setattr(ch17.TinyPrefillDecode, "decode", decode)
    kwargs = dict(handoff_mode=mode, label="baseline_cpu_decode", iters=2, warmup=1, prefill_ranks=sources)
    if fault in (None, "idle", "multi_source"):
        ch17._run_torchrun_worker(cfg, **kwargs)
        assert receiver.calls == (0 if idle else 3 * receiver.receives_per_iteration)
        assert receipts[0]["timed_output"].shape == (
            0 if idle else sources * cfg.requests_per_rank, cfg.batch_size, cfg.hidden_size
        )
        assert torch.isfinite(receipts[0]["timed_output"]).all()
    else:
        slot = {"output": "decode output slot", "seed": "seed receive slot"}.get(fault, "KV receive slot")
        with pytest.raises(RuntimeError, match=rf"sample 1.*{slot}"):
            ch17._run_torchrun_worker(cfg, **kwargs)
        assert receiver.calls == 2 * receiver.receives_per_iteration
        assert receipts == []
