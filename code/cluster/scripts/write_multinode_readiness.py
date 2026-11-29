"""Write the cluster suite's multi-node readiness artifact."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path


def _split(raw: str) -> list[str]:
    return raw.replace(",", " ").split()


def main(argv: list[str]) -> None:
    (
        out_path,
        run_id,
        hosts_raw,
        labels_raw,
        strict_flag,
        modern_flag,
        vllm_request_rate_flag,
        vllm_multinode_flag,
        train_step_flag,
        train_step_multinode_flag,
        strict_completeness_flag,
        fio_file_size,
        oob_if,
        socket_ifname,
        nccl_ib_hca,
        vllm_profile_class,
        vllm_profile_reason,
        vllm_model,
        vllm_tp,
        vllm_isl,
        vllm_osl,
        vllm_concurrency_range,
        vllm_repeats,
        vllm_request_rate_range,
        vllm_request_rate_repeats,
        vllm_request_rate_max_concurrency,
        vllm_request_rate_num_prompts,
        status,
        *message_args,
    ) = argv
    strict = bool(int(strict_flag))
    modern = bool(int(modern_flag))
    run_vllm_request_rate_sweep = bool(int(vllm_request_rate_flag))
    run_vllm_multinode = bool(int(vllm_multinode_flag))
    run_train_step = bool(int(train_step_flag))
    train_step_multi_node = bool(int(train_step_multinode_flag))
    strict_canonical_completeness = bool(int(strict_completeness_flag))
    messages = [message for message in message_args if message]

    hosts = [host.strip() for host in hosts_raw.split(",") if host.strip()]
    labels = [label.strip() for label in labels_raw.split(",") if label.strip()]

    payload = {
        "run_id": run_id,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": status,
        "ready": status == "ok",
        "strict_multinode_readiness": strict,
        "inputs": {
            "hosts": hosts,
            "labels": labels,
            "host_count": len(hosts),
            "label_count": len(labels),
            "modern_llm_profile": modern,
            "run_vllm_request_rate_sweep": run_vllm_request_rate_sweep,
            "run_vllm_multinode": run_vllm_multinode,
            "run_train_step": run_train_step,
            "train_step_multi_node": train_step_multi_node,
            "strict_canonical_completeness": strict_canonical_completeness,
            "fio_file_size": fio_file_size,
            "oob_if": oob_if or None,
            "socket_ifname": socket_ifname or None,
            "nccl_ib_hca": nccl_ib_hca or None,
            "vllm_profile": {
                "class": vllm_profile_class,
                "selection_reason": vllm_profile_reason,
                "model": vllm_model,
                "tp": int(vllm_tp) if vllm_tp else None,
                "isl": int(vllm_isl),
                "osl": int(vllm_osl),
                "concurrency_range": _split(vllm_concurrency_range),
                "repeats": int(vllm_repeats),
                "request_rate_enabled": run_vllm_request_rate_sweep,
                "request_rate_range": _split(vllm_request_rate_range),
                "request_rate_repeats": int(vllm_request_rate_repeats),
                "request_rate_max_concurrency": int(vllm_request_rate_max_concurrency),
                "request_rate_num_prompts": int(vllm_request_rate_num_prompts) if vllm_request_rate_num_prompts else None,
            },
        },
        "messages": messages,
        "checks": {
            "labels_explicit": bool(labels_raw.strip()),
            "interface_binding_explicit": bool((socket_ifname or "").strip()),
            "modern_profile_has_multinode_vllm": (not modern) or run_vllm_multinode,
            "train_step_has_multinode_enabled": (not run_train_step) or train_step_multi_node,
            "vllm_multinode_host_shape_valid": (not run_vllm_multinode) or len(hosts) == 2,
        },
    }
    Path(out_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
