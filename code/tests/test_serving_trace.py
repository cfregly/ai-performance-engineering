"""Real JSONL/CLI ingestion preserves incomplete requests and token gaps."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from core.analysis.serving_trace import main, summarize


def trace():
    return [
        {
            "request_id": "fast",
            "arrival_s": 0.0,
            "token_timestamps_s": [0.125, 0.25, 0.375],
            "finish_s": 0.5,
            "status": "completed",
        },
        {
            "request_id": "stall",
            "arrival_s": 0.0,
            "token_timestamps_s": [0.125, 0.25, 0.875],
            "finish_s": 1.0,
            "status": "completed",
        },
        {
            "request_id": "failed",
            "arrival_s": 0.0,
            "token_timestamps_s": [0.25],
            "finish_s": 0.75,
            "status": "failed",
        },
        {
            "request_id": "cancelled",
            "arrival_s": 0.125,
            "token_timestamps_s": [],
            "finish_s": 0.5,
            "status": "cancelled",
        },
    ]


def test_goodput_uses_per_request_slo_and_keeps_failed_records():
    report = summarize(trace(), max_ttft_s=0.25, max_tpot_s=0.5, max_itl_s=0.25)
    assert report["total_requests"] == 4
    assert report["completed_requests"] == 2
    assert report["failed_requests"] == report["cancelled_requests"] == 1
    assert report["slo_attainment_fraction"] == 0.25
    assert report["goodput_requests_per_second"] == 1.0
    assert report["goodput_tokens_per_second"] == 3.0
    assert report["emitted_tokens_per_second"] == 7.0
    assert report["completed_tokens_per_second"] == 6.0
    assert report["requests"][1]["tpot_s"] == 0.375
    assert report["requests"][1]["max_itl_s"] == 0.625
    assert report["requests"][3]["ttft_s"] is None


def test_one_token_request_has_no_invented_tpot():
    row = {
        "request_id": 1,
        "arrival_s": 2.0,
        "token_timestamps_s": [2.25],
        "finish_s": 2.5,
        "status": "completed",
    }
    report = summarize([row], max_ttft_s=0.25, max_tpot_s=0.0)
    assert report["requests"][0]["tpot_s"] is None
    assert report["requests"][0]["meets_slo"]


def test_trace_preserves_source_timestamps_failure_reason_and_extra_fields():
    records = trace()
    records[2].update(error="worker stopped after one token", model="example-model")
    report = summarize(records, max_ttft_s=0.25, max_tpot_s=0.5)
    failed = report["requests"][2]
    assert failed["token_timestamps_s"] == records[2]["token_timestamps_s"]
    assert failed["error"] == "worker stopped after one token"
    assert failed["model"] == "example-model"
    records[2]["token_timestamps_s"].append(0.5)
    assert failed["token_timestamps_s"] == [0.25]


@pytest.mark.parametrize(
    "change",
    [
        {"token_timestamps_s": [0.5, 0.25]},
        {"finish_s": 0.1},
        {"arrival_s": float("nan")},
        {"status": "unknown"},
        {"token_timestamps_s": []},
    ],
)
def test_malformed_completed_record_fails(change):
    row = trace()[0] | change
    with pytest.raises(ValueError):
        summarize([row], max_ttft_s=1.0, max_tpot_s=1.0)


def test_real_cli_roundtrip_and_registration(tmp_path):
    from core.tools.tools_commands import TOOLS

    assert TOOLS["serving-trace"].module_name == "core.analysis.serving_trace"
    source, output = tmp_path / "requests.jsonl", tmp_path / "metrics.json"
    source.write_text("\n".join(json.dumps(row) for row in trace()))
    assert (
        main(
            [
                "--trace",
                str(source),
                "--ttft-ms",
                "250",
                "--tpot-ms",
                "500",
                "--max-itl-ms",
                "250",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text())["slo_attainment_fraction"] == 0.25
    # Exercise the registered umbrella command, including its argument forwarding.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cli.aisp",
            "tools",
            "serving-trace",
            "--",
            "--trace",
            str(source),
            "--ttft-ms",
            "250",
            "--tpot-ms",
            "500",
            "--max-itl-ms",
            "250",
            "--output",
            str(output),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert report["slo_attainment_fraction"] == 0.25
    assert report["total_requests"] == 4


def graded_trace():
    rows = trace()
    for row, charge in zip(rows, (0.10, 0.20, 0.03, 0.07), strict=True):
        row["charged_usd"] = charge
        if row["status"] == "completed":
            row.update(grader_id="exact-v1", answer_correct=row["request_id"] == "fast")
    return rows


def graded_report(rows):
    return summarize(rows, max_ttft_s=0.25, max_tpot_s=0.5, max_itl_s=0.25, graded=True)


def test_grades_intersect_with_slo_and_include_all_attempt_costs():
    rows = graded_trace()
    assert "graded" not in summarize(rows, max_ttft_s=0.25, max_tpot_s=0.5)
    report = graded_report(rows)
    assert report["graded"] == {
        "grader_id": "exact-v1",
        "correct_requests": 1,
        "correct_slo_requests": 1,
        "correct_goodput_requests_per_second": 1.0,
        "missing_charges": 0,
        "total_charged_usd": 0.4,
        "usd_per_correct_answer": 0.4,
        "usd_per_correct_slo_answer": 0.4,
    }
    rows[0]["answer_correct"], rows[1]["answer_correct"] = False, True
    stalled = graded_report(rows)
    assert stalled["slo_attainment_fraction"] == report["slo_attainment_fraction"]
    assert stalled["graded"]["usd_per_correct_answer"] == 0.4
    assert stalled["graded"]["correct_goodput_requests_per_second"] == 0
    assert stalled["graded"]["usd_per_correct_slo_answer"] is None
    rows[1]["answer_correct"] = False
    assert graded_report(rows)["graded"]["usd_per_correct_answer"] is None


def test_missing_and_explicit_zero_charges_are_distinct():
    rows = graded_trace()
    for row in rows:
        row["charged_usd"] = 0
    assert graded_report(rows)["graded"]["usd_per_correct_answer"] == 0
    del rows[2]["charged_usd"]
    rows[3]["charged_usd"] = None
    summary = graded_report(rows)["graded"]
    assert summary["missing_charges"] == 2
    assert summary["total_charged_usd"] is None
    assert summary["usd_per_correct_answer"] is None
    assert summary["usd_per_correct_slo_answer"] is None
    assert summary["correct_slo_requests"] == 1


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (0, {"answer_correct": 1}),
        (1, {"answer_correct": None}),
        (0, {"grader_id": " "}),
        (1, {"grader_id": "other-v1"}),
        (2, {"answer_correct": True}),
        (3, {"charged_usd": True}),
        (2, {"charged_usd": -0.01}),
        (1, {"charged_usd": float("inf")}),
        (0, {"charged_usd": "0"}),
    ],
)
def test_graded_report_rejects_ambiguous_evidence(index, change):
    rows = graded_trace()
    rows[index].update(change)
    with pytest.raises(ValueError):
        graded_report(rows)


@pytest.mark.parametrize("marker", [
    {"max_token_ids_per_sse_event": 2},
    {"token_timing_scope": "observed_chunk_event_only"},
])
def test_grouped_tokens_retain_ttft_and_cost_but_cannot_earn_goodput(marker):
    row = graded_trace()[0] | marker
    row.update(token_timestamps_s=[0.125, 0.125], meets_slo=True, tpot_s=0, max_itl_s=0)
    report = graded_report([row])
    request = report["requests"][0]
    assert request["ttft_s"] == 0.125
    assert request["tpot_s"] is request["max_itl_s"] is None
    assert not request["meets_slo"]
    assert report["emitted_tokens_per_second"] == 4
    assert report["goodput_requests_per_second"] == report["goodput_tokens_per_second"] == 0
    assert report["graded"]["usd_per_correct_answer"] == 0.1
    assert report["graded"]["usd_per_correct_slo_answer"] is None


def test_equal_timestamps_without_grouping_evidence_remain_eligible():
    row = trace()[0] | {"token_timestamps_s": [0.125, 0.125]}
    report = summarize([row], max_ttft_s=0.25, max_tpot_s=0)
    assert report["requests"][0]["meets_slo"]


@pytest.mark.parametrize("change", [
    {"max_token_ids_per_sse_event": True},
    {"max_token_ids_per_sse_event": 0},
    {"max_token_ids_per_sse_event": 4},
    {"token_timing_scope": "unknown"},
    {"token_timing_scope": "observed_per_token_event", "max_token_ids_per_sse_event": 2},
    {"token_timing_scope": "observed_chunk_event_only", "max_token_ids_per_sse_event": 1},
])
def test_invalid_timing_metadata_fails(change):
    with pytest.raises(ValueError):
        summarize([trace()[0] | change], max_ttft_s=1, max_tpot_s=1)


def test_graded_cli_retains_source_and_can_hide_rows(tmp_path, capsys):
    source = tmp_path / "requests.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in graded_trace()))
    args = ["--trace", str(source), "--ttft-ms", "250", "--tpot-ms", "500", "--graded"]
    assert main([*args, "--summary-only"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "requests" not in report
    assert report["graded"]["usd_per_correct_slo_answer"] == 0.4
    original = source.read_bytes()
    with pytest.raises(SystemExit):
        main([*args, "--output", str(source)])
    assert source.read_bytes() == original
    with pytest.raises(SystemExit):
        main([*args, "--summary-only", "--output", str(tmp_path / "unexpected")])


def test_no_completed_requests_cannot_produce_a_unit_price():
    report = graded_report(graded_trace()[2:])["graded"]
    assert report["correct_requests"] == report["correct_slo_requests"] == 0
    assert report["total_charged_usd"] == 0.10
    assert report["usd_per_correct_answer"] is report["usd_per_correct_slo_answer"] is None
