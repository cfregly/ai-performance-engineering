"""Compute serving latency and SLO goodput from actual request timestamps.

JSONL rows: request_id, arrival_s, token_timestamps_s, finish_s, status.
Status is completed, failed, or cancelled. Failed/partial requests remain in the
denominator and retain their emitted tokens. No duration is synthesized.
"""

import argparse
import json
import math
from pathlib import Path


def _timing_scope(record, token_count):
    """Honor explicit SSE grouping. Equal timestamps alone cannot identify a chunk."""
    scope = record.get("token_timing_scope")
    if "token_timing_scope" in record and scope not in (
        "observed_per_token_event", "observed_chunk_event_only"
    ):
        raise ValueError("invalid token_timing_scope")
    if "max_token_ids_per_sse_event" in record:
        maximum = record["max_token_ids_per_sse_event"]
        minimum = 1 if token_count else 0
        if type(maximum) is not int or not minimum <= maximum <= token_count:
            raise ValueError("max_token_ids_per_sse_event is inconsistent with emitted tokens")
        observed = "observed_chunk_event_only" if maximum > 1 else "observed_per_token_event"
        if scope is not None and scope != observed:
            raise ValueError("token_timing_scope conflicts with max_token_ids_per_sse_event")
        return observed
    if scope == "observed_chunk_event_only" and token_count < 2:
        raise ValueError("chunk timing requires multiple tokens")
    return scope


def _graded_summary(requests, elapsed):
    """Count supplied grades over one trace and include every attempt in the bill."""
    grader = None
    correct = on_time = 0
    charges = []
    for row in requests:
        charge = row.get("charged_usd")
        if charge is not None:
            if type(charge) not in (int, float) or not math.isfinite(charge) or charge < 0:
                raise ValueError("charged_usd must be a finite nonnegative number or null")
            charges.append(charge)

        verdict = row.get("answer_correct")
        if row["status"] != "completed":
            if verdict is not None and verdict is not False:
                raise ValueError("only completed requests can be graded correct")
            continue
        if type(verdict) is not bool:
            raise ValueError("graded completions require a boolean answer_correct")
        grader_id = row.get("grader_id")
        if not isinstance(grader_id, str) or not grader_id.strip():
            raise ValueError("graded completions require a nonempty grader_id")
        if grader is not None and grader != grader_id:
            raise ValueError("all completed requests must use the same grader_id")
        grader = grader_id
        if verdict:
            correct += 1
            on_time += int(row["meets_slo"])

    missing = len(requests) - len(charges)
    total = None if missing else math.fsum(charges)
    return {
        "grader_id": grader,
        "correct_requests": correct,
        "correct_slo_requests": on_time,
        "correct_goodput_requests_per_second": on_time / elapsed,
        "missing_charges": missing,
        "total_charged_usd": total,
        "usd_per_correct_answer": total / correct if correct and total is not None else None,
        "usd_per_correct_slo_answer": total / on_time if on_time and total is not None else None,
    }


def summarize(records, *, max_ttft_s, max_tpot_s, max_itl_s=None, graded=False):
    limits = [max_ttft_s, max_tpot_s] + ([] if max_itl_s is None else [max_itl_s])
    if any(not math.isfinite(v) or v < 0 for v in limits):
        raise ValueError("SLO limits must be finite and nonnegative")
    if not records:
        raise ValueError("trace contains no request records")
    seen = set()
    requests = []
    for index, record in enumerate(records, start=1):
        request_id = record["request_id"]
        if type(request_id) not in (str, int) or request_id in seen:
            raise ValueError("request IDs must be unique strings or integers")
        seen.add(request_id)
        status = record["status"]
        if status not in {"completed", "failed", "cancelled"}:
            raise ValueError(f"invalid status in record {index}")
        arrival, finish = record["arrival_s"], record["finish_s"]
        tokens = record["token_timestamps_s"]
        if not isinstance(tokens, list):
            raise ValueError("token_timestamps_s must be a list")
        timestamps = [arrival, *tokens, finish]
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in timestamps):
            raise ValueError("timestamps must be finite numbers")
        if any(a > b for a, b in zip(timestamps, timestamps[1:], strict=False)):
            raise ValueError(f"timestamps are not ordered in record {index}")
        if status == "completed" and not tokens:
            raise ValueError(f"completed request in record {index} has no output tokens")
        ttft = tokens[0] - arrival if tokens else None
        scope = _timing_scope(record, len(tokens))
        chunked = scope == "observed_chunk_event_only"
        intervals = [] if chunked else [b - a for a, b in zip(tokens, tokens[1:], strict=False)]
        tpot = sum(intervals) / len(intervals) if intervals else None
        max_itl = max(intervals) if intervals else None
        eligible = (
            status == "completed"
            and not chunked
            and ttft <= max_ttft_s
            and (tpot is None or tpot <= max_tpot_s)
            and (max_itl_s is None or max_itl is None or max_itl <= max_itl_s)
        )
        requests.append(
            {
                **record,
                **({"token_timing_scope": scope} if scope else {}),
                "token_timestamps_s": list(tokens),
                "request_id": request_id,
                "status": status,
                "arrival_s": arrival,
                "finish_s": finish,
                "emitted_tokens": len(tokens),
                "ttft_s": ttft,
                "tpot_s": tpot,
                "max_itl_s": max_itl,
                "meets_slo": eligible,
            }
        )
    elapsed = max(r["finish_s"] for r in requests) - min(r["arrival_s"] for r in requests)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("trace observation interval must be positive")
    completed = [r for r in requests if r["status"] == "completed"]
    good = [r for r in requests if r["meets_slo"]]
    report = {
        "observation_seconds": elapsed,
        "total_requests": len(requests),
        "completed_requests": len(completed),
        "failed_requests": sum(r["status"] == "failed" for r in requests),
        "cancelled_requests": sum(r["status"] == "cancelled" for r in requests),
        "slo_attainment_fraction": len(good) / len(requests),
        "goodput_requests_per_second": len(good) / elapsed,
        "goodput_tokens_per_second": sum(r["emitted_tokens"] for r in good) / elapsed,
        "emitted_tokens_per_second": sum(r["emitted_tokens"] for r in requests) / elapsed,
        "completed_tokens_per_second": sum(r["emitted_tokens"] for r in completed) / elapsed,
        "slos": {"max_ttft_s": max_ttft_s, "max_tpot_s": max_tpot_s, "max_itl_s": max_itl_s},
        "requests": requests,
    }
    if graded:
        report["graded"] = _graded_summary(requests, elapsed)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="JSONL request timestamp records")
    parser.add_argument("--ttft-ms", type=float, required=True)
    parser.add_argument("--tpot-ms", type=float, required=True)
    parser.add_argument("--max-itl-ms", type=float)
    parser.add_argument(
        "--graded", action="store_true",
        help=(
            "Use supplied answer_correct and grader_id on completions. "
            "Include charged_usd for every attempt to compute cost."
        ),
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path)
    output.add_argument(
        "--summary-only", action="store_true", help="Print aggregate metrics without request rows."
    )
    args = parser.parse_args(argv)
    if args.output and args.output.exists() and args.trace.samefile(args.output):
        parser.error("output must differ from the input trace")
    records = []
    for line_number, line in enumerate(args.trace.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("each record must be an object")
            records.append(record)
        except (json.JSONDecodeError, ValueError) as exc:
            parser.error(f"{args.trace}:{line_number}: {exc}")
    try:
        result = summarize(
            records,
            graded=args.graded,
            max_ttft_s=args.ttft_ms / 1000,
            max_tpot_s=args.tpot_ms / 1000,
            max_itl_s=None if args.max_itl_ms is None else args.max_itl_ms / 1000,
        )
        if args.summary_only:
            del result["requests"]
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
