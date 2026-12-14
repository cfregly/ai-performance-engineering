"""Check artifact selection and command wiring without simulating profiler results."""

from pathlib import Path

import pytest

from core.profile_insights import (
    _collect_profile_role_files,
    _group_profile_pairs,
    assess_profile_pair_health,
    explain_profile_artifact,
)
from core.profiling.profiler_config import ProfilerConfig


@pytest.mark.parametrize("suffix", ["", ".ncu-rep", ".ncu-repz"])
def test_explicit_ncu_output_name_across_tool_versions(suffix: str) -> None:
    output = "attempt.1" + suffix
    command = ProfilerConfig().get_ncu_command_for_target(output, ["workload"])
    assert command[command.index("-o") + 1] == "attempt.1" + (suffix or ".ncu-rep")


@pytest.mark.parametrize("first", [".ncu-rep", ".ncu-repz"])
def test_ncu_discovery_preserves_roles_and_excludes_sidecars(tmp_path: Path, first: str) -> None:
    from core.profiling.ncu_summary import NCU_REPORT_SUFFIXES

    baseline = tmp_path / f"pipeline__baseline{first}"
    optimized = tmp_path / "pipeline__optimized.ncu-repz"
    for path in (
        baseline,
        optimized,
        tmp_path / "pipeline__baseline.ncu-repz.command.json",
        tmp_path / "pipeline__optimized.ncu-repz.partial",
        tmp_path / "stray.ncu-replay",
    ):
        path.touch()
    files = _collect_profile_role_files(tmp_path, NCU_REPORT_SUFFIXES)
    assert files == ([baseline], [optimized])
    assert _group_profile_pairs(*files) == {
        "pipeline": {"baseline": [baseline], "optimized": [optimized]}
    }
    health = assess_profile_pair_health(tmp_path)
    assert health["has_ncu_rep_pair"] and not health["has_nsys_pair"]


def test_compressed_report_reaches_ncu_import_and_fails_without_tool(
    tmp_path: Path, monkeypatch
) -> None:
    report = tmp_path / "pipeline.ncu-repz"
    report.touch()
    monkeypatch.setenv("PATH", str(tmp_path))
    result = explain_profile_artifact(report)
    assert not result["success"]
    assert "ncu not found" in str(result)

    from typer.testing import CliRunner

    from cli.aisp import app

    cli = CliRunner().invoke(app, ["profile", "ncu-summary", str(report)])
    assert cli.exit_code == 1
    assert "ncu not found" in cli.output


def test_nsys_environment_omission_is_an_explicit_capture_option(monkeypatch) -> None:
    config = ProfilerConfig()
    monkeypatch.delenv("AISP_NSYS_DISCARD_ENVIRONMENT", raising=False)
    assert "--discard-environment=true" not in config.get_nsys_command("trace", "workload.py")
    monkeypatch.setenv("AISP_NSYS_DISCARD_ENVIRONMENT", "1")
    command = config.get_nsys_command("trace", "workload.py")
    assert command.index("--discard-environment=true") < command.index("workload.py")
    monkeypatch.setenv("AISP_NSYS_DISCARD_ENVIRONMENT", "invalid")
    with pytest.raises(ValueError, match="AISP_NSYS_DISCARD_ENVIRONMENT"):
        config.get_nsys_command("trace", "workload.py")
