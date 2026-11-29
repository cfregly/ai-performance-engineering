"""Focused controls for the first registry-tool completeness repairs."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.scripts.utilities.calculate_cost_per_token import (
    calculate_cost_per_token,
    generate_cost_report,
)
from core.scripts.utilities.compare_precision_accuracy import (
    PRECISION_REQUESTS,
    _build_perplexity_command,
    generate_comparison_report,
)
from core.tools.tools_commands import TOOLS


CODE_ROOT = Path(__file__).resolve().parents[1]


def _offline_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(CODE_ROOT),
        }
    )
    return environment


def test_cost_report_preserves_energy_math_and_labels_hardware_cost_parity() -> None:
    metrics = calculate_cost_per_token(
        avg_power_watts=400.0,
        throughput_tokens_per_sec=1_000.0,
        electricity_cost_per_kwh=0.16,
        pue=1.5,
    )

    assert metrics["energy_per_token_joules"] == pytest.approx(0.6)
    assert metrics["cost_per_token_usd"] == pytest.approx(2.6666666666666667e-08)
    assert metrics["cost_per_million_tokens_usd"] == pytest.approx(0.02666666666666667)

    report = generate_cost_report("fixture", metrics)

    assert "### Hardware Cost and Electricity Spending" in report
    assert "Tokens until cumulative electricity cost equals hardware cost" in report
    assert "2,250,000,000,000" in report
    assert "This energy-only model compares cumulative electricity spending" in report
    assert "Break-even Analysis" not in report
    assert "Tokens to break even" not in report


def test_cost_report_handles_zero_electricity_rate() -> None:
    metrics = calculate_cost_per_token(
        avg_power_watts=400.0,
        throughput_tokens_per_sec=1_000.0,
        electricity_cost_per_kwh=0.0,
        pue=1.5,
    )

    assert metrics["cost_per_token_usd"] == 0.0
    assert metrics["tokens_per_dollar"] is None
    report = generate_cost_report("zero-rate", metrics)
    assert "Hardware-cost parity from electricity spending" in report
    assert "selected electricity rate produces no positive electricity cost" in report
    assert "Tokens per Dollar**: unbounded by positive electricity cost" in report


def test_precision_report_names_the_child_resolved_fp8_mode(tmp_path: Path) -> None:
    output = tmp_path / "comparison.md"
    generate_comparison_report(
        {
            "fp8": {
                "perplexity": 3.5,
                "avg_loss": 1.25,
                "tokens_evaluated": 128,
                "fp8_mode_requested": "auto",
                "fp8_mode_effective": "weight-only",
            }
        },
        "fixture.tokens",
        output,
    )

    report = output.read_text(encoding="utf-8")
    assert "| Precision | Effective FP8 Mode |" in report
    assert "| FP8 | weight-only | 3.500 | 1.2500 | 128 |" in report


@pytest.mark.parametrize(("precision", "expected"), PRECISION_REQUESTS.items())
def test_every_precision_child_command_receives_the_shared_seed(
    tmp_path: Path,
    precision: str,
    expected: tuple[str, str],
) -> None:
    dtype, fp8_mode = expected
    command = _build_perplexity_command(
        tmp_path / "tokens.txt",
        dtype,
        fp8_mode,
        seq_len=32,
        stride=16,
        seed=314,
        output_json=tmp_path / "metrics.json",
    )

    assert command[command.index("--seed") + 1] == "314"
    assert command[command.index("--dtype") + 1] == dtype
    assert command[command.index("--fp8-mode") + 1] == fp8_mode


def test_repeated_real_precision_runs_share_weights_and_token_count(tmp_path: Path) -> None:
    dataset = tmp_path / "minimal.tokens"
    dataset.write_text("0 1 2\n", encoding="utf-8")
    payloads = []

    for run_index in range(2):
        output_json = tmp_path / f"comparison-{run_index}.json"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "cli.aisp",
                "tools",
                "compare-precision",
                "--",
                "--dataset",
                str(dataset),
                "--precisions",
                "fp32",
                "--seq-len",
                "1",
                "--stride",
                "1",
                "--seed",
                "314",
                "--output",
                str(tmp_path / f"comparison-{run_index}.md"),
                "--output-json",
                str(output_json),
            ],
            cwd=CODE_ROOT,
            env=_offline_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        payloads.append(json.loads(output_json.read_text(encoding="utf-8")))

    assert payloads[0] == payloads[1]
    receipt = payloads[0]["fp32"]
    assert receipt["seed"] == 314
    assert receipt["input_token_count"] == 3
    assert receipt["tokens_evaluated"] == 1
    assert receipt["dtype"] == "float32"
    assert receipt["fp8_mode_effective"] == "none"
    assert receipt["workload"]["model"] == "GPTModel"


def test_dump_hw_reports_expected_unavailability_without_false_errors() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "cli.aisp",
            "tools",
            "dump-hw",
            "--",
            "--fast",
        ],
        cwd=CODE_ROOT,
        env=_offline_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Hardware Capabilities Report" in completed.stdout
    assert "UNAVAILABLE: CUDA not available" in completed.stdout
    assert "ERROR:" not in completed.stdout
    assert "SKIPPED: CUDA extension build check disabled (--fast)." in completed.stdout
    assert TOOLS["dump-hw"].description == "Print a formatted hardware capability report."


def test_compare_precision_propagates_the_real_child_failure(tmp_path: Path) -> None:
    dataset = tmp_path / "too-short.tokens"
    dataset.write_text("1 2\n", encoding="utf-8")
    report = tmp_path / "comparison.md"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "cli.aisp",
            "tools",
            "compare-precision",
            "--",
            "--dataset",
            str(dataset),
            "--precisions",
            "fp32",
            "--seq-len",
            "4",
            "--stride",
            "1",
            "--output",
            str(report),
        ],
        cwd=CODE_ROOT,
        env=_offline_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 1
    assert "child exit code: 1" in completed.stderr
    assert "Token file too short for requested sequence length." in completed.stderr
    assert "No results collected" not in completed.stdout
    assert not report.exists()


def test_compare_precision_child_has_no_fixed_subprocess_timeout() -> None:
    source_path = CODE_ROOT / "core" / "scripts" / "utilities" / "compare_precision_accuracy.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    run_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "subprocess"
        and node.func.attr == "run"
    ]

    assert len(run_calls) == 1
    assert "timeout" not in {keyword.arg for keyword in run_calls[0].keywords}
