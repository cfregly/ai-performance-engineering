"""Focused contracts for distributed-training pipeline result evidence."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from labs.train_distributed.pipeline import (
    PipelineConfig,
    PipelineExperiment,
    _build_toy_model,
)
from labs.train_distributed.training_utils import pipeline_child_result
from labs.train_distributed.training_utils.child_result import CONTRACT_ENV
from labs.train_distributed.training_utils.pipeline_child_result import (
    PIPELINE_INPUT_NAMES,
    PIPELINE_OUTPUT_NAMES,
    make_pipeline_child_result_contract,
    pipeline_parameter_count,
    prepare_pipeline_child_result,
    publish_pipeline_child_result,
)


PIPELINE_PAIRS = (
    ("pipeline_1f1b", 256, 2048, 12, False),
    ("pipeline_dualpipe", 256, 2048, 12, False),
    ("pipeline_dualpipev", 256, 2048, 12, False),
    ("pipeline_gpipe", 256, 2048, 12, False),
    ("pipeline_1f1b_multigpu", 1024, 2048, 12, True),
    ("pipeline_1f1b_to_gpipe_multigpu", 1024, 2048, 12, True),
    ("pipeline_dualpipe_multigpu", 64, 500, 6, True),
    ("pipeline_dualpipev_multigpu", 64, 500, 6, True),
    ("pipeline_gpipe_multigpu", 1024, 2048, 12, True),
    ("pipeline_gpipe_to_dualpipe_multigpu", 1024, 2048, 12, True),
    ("pipeline_gpipe_to_dualpipev_multigpu", 1024, 2048, 12, True),
)


def _cpu_experiment(*, schedule: str) -> PipelineExperiment:
    config = PipelineConfig(
        schedule=schedule,
        n_stages=2,
        batch_size=8,
        micro_batch_size=2,
        input_dim=3,
        hidden_dim=5,
        depth=6,
        learning_rate=1e-3,
        non_blocking=False,
        dtype=torch.float64,
        seed=42,
        dual_window=2,
    )
    torch.manual_seed(config.seed)
    experiment = PipelineExperiment.__new__(PipelineExperiment)
    experiment.config = config
    experiment.devices = ["cpu", "cpu"]
    experiment.model = _build_toy_model(
        config.input_dim,
        config.hidden_dim,
        config.depth,
    ).to(config.dtype)
    experiment.stages = experiment._split_into_stages()
    experiment.optimizers = [
        torch.optim.Adam(stage.parameters(), lr=config.learning_rate)
        for stage in experiment.stages
    ]
    experiment.criterion = nn.MSELoss()
    return experiment


def test_pipeline_parameter_count_matches_real_model() -> None:
    model = _build_toy_model(input_dim=3, hidden_dim=5, depth=6)

    assert pipeline_parameter_count(input_dim=3, hidden_dim=5, depth=6) == sum(
        parameter.numel() for parameter in model.parameters()
    )
    with pytest.raises(ValueError, match="must be positive"):
        pipeline_parameter_count(input_dim=0, hidden_dim=5, depth=6)


def test_pipeline_contract_describes_complete_training_outputs() -> None:
    contract = make_pipeline_child_result_contract(
        "pipeline-gpipe",
        batch_size=256,
        input_dim=50,
        hidden_dim=2048,
        depth=12,
    )

    contract.validate()
    assert contract.input_names == PIPELINE_INPUT_NAMES
    assert contract.output_names == PIPELINE_OUTPUT_NAMES
    assert contract.per_rank_batch_size == 256
    assert contract.parameter_count == sum(
        parameter.numel()
        for parameter in _build_toy_model(50, 2048, 12).parameters()
    )
    assert contract.independent_reference == (
        "monolithic-sequential-microbatch-adam-replay"
    )
    assert contract.precision_flags.tf32 is True
    assert contract.collective_type is None
    assert contract.collective_algorithm is None


def test_pipeline_prepare_rejects_a_shape_override_outside_its_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = _cpu_experiment(schedule="gpipe")
    mismatched = make_pipeline_child_result_contract(
        "pipeline-gpipe-unit",
        batch_size=experiment.config.batch_size + 1,
        input_dim=experiment.config.input_dim,
        hidden_dim=experiment.config.hidden_dim,
        depth=experiment.config.depth,
    )
    monkeypatch.setattr(pipeline_child_result, "child_result_requested", lambda: True)
    monkeypatch.setenv(CONTRACT_ENV, json.dumps(mismatched.to_dict()))

    with pytest.raises(RuntimeError, match="requested batch size differs"):
        prepare_pipeline_child_result(experiment)


@pytest.mark.parametrize(
    ("selector", "batch_size", "hidden_dim", "depth", "multigpu"),
    PIPELINE_PAIRS,
)
def test_pipeline_factories_retain_diagnostics_and_fail_closed_publicly(
    selector: str,
    batch_size: int,
    hidden_dim: int,
    depth: int,
    multigpu: bool,
) -> None:
    modules = [
        importlib.import_module(f"labs.train_distributed.{variant}_{selector}")
        for variant in ("baseline", "optimized")
    ]
    benchmarks = [module.get_benchmark() for module in modules]

    assert all(benchmark._child_result_contract is None for benchmark in benchmarks)
    baseline_contract = benchmarks[0]._diagnostic_child_result_contract
    assert benchmarks[1]._diagnostic_child_result_contract == baseline_contract
    assert baseline_contract.per_rank_batch_size == batch_size
    assert baseline_contract.parameter_count == pipeline_parameter_count(
        input_dim=50,
        hidden_dim=hidden_dim,
        depth=depth,
    )
    for benchmark in benchmarks:
        assert benchmark._config_arg_map == {
            "iterations": "--steps",
            "seed": "--seed",
        }
        config = benchmark.get_config()
        assert config.nproc_per_node == 1
        assert config.multi_gpu_required is multigpu
        assert config.minimum_visible_gpus == (2 if multigpu else None)
        assert config.required_world_size == (1 if multigpu else None)
        unavailable_reason = benchmark.validate_result()
        assert unavailable_reason.startswith(
            "Pipeline speed comparison is unavailable for "
        )
        assert benchmark.comparison_unavailable_reason == unavailable_reason
        assert baseline_contract.profile in unavailable_reason
        assert "different FP32 optimizer trajectories" in unavailable_reason
        with pytest.raises(RuntimeError, match="Pipeline speed comparison is unavailable"):
            benchmark.get_torchrun_spec(config)
        if multigpu:
            assert benchmark._base_args[
                benchmark._base_args.index("--n-stages") + 1
            ] == "2"
            assert benchmark._base_args[
                benchmark._base_args.index("--device-ids") + 1
            ] == "0,1"


def test_pipeline_optimized_arms_keep_the_pair_learning_rate() -> None:
    root = Path(__file__).resolve().parents[1] / "labs" / "train_distributed"
    same_schedule_optimized = (
        "optimized_pipeline_1f1b.py",
        "optimized_pipeline_dualpipe.py",
        "optimized_pipeline_dualpipev.py",
        "optimized_pipeline_gpipe.py",
        "optimized_pipeline_1f1b_multigpu.py",
        "optimized_pipeline_dualpipe_multigpu.py",
        "optimized_pipeline_dualpipev_multigpu.py",
        "optimized_pipeline_gpipe_multigpu.py",
    )

    for filename in same_schedule_optimized:
        source = (root / filename).read_text(encoding="utf-8")
        assert "learning_rate=args.learning_rate," in source
        assert "learning_rate=args.learning_rate * 2" not in source


@pytest.mark.parametrize("schedule", ["gpipe", "1f1b", "dualpipe", "dualpipev"])
def test_pipeline_producer_replays_exact_batches_and_full_outputs(
    schedule: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    experiment = _cpu_experiment(schedule=schedule)
    inputs = torch.empty(
        experiment.config.batch_size,
        experiment.config.input_dim,
        dtype=experiment.config.dtype,
    )
    targets = torch.empty_like(inputs)
    monkeypatch.setattr(pipeline_child_result, "child_result_requested", lambda: True)
    contract = make_pipeline_child_result_contract(
        f"pipeline-{schedule}-unit",
        batch_size=experiment.config.batch_size,
        input_dim=experiment.config.input_dim,
        hidden_dim=experiment.config.hidden_dim,
        depth=experiment.config.depth,
    )
    monkeypatch.setenv(CONTRACT_ENV, json.dumps(contract.to_dict()))
    context = prepare_pipeline_child_result(experiment)
    assert context is not None

    for _ in range(3):
        inputs.normal_()
        targets.normal_()
        experiment.run_batch(inputs, targets)
    with torch.inference_mode():
        initial_prediction = context.oracle(inputs).detach().clone()

    captured: dict[str, object] = {}

    def capture_result(**kwargs):
        captured.update(kwargs)
        return Path("pipeline-result.pt")

    monkeypatch.setattr(
        pipeline_child_result,
        "write_training_child_result",
        capture_result,
    )
    result = publish_pipeline_child_result(
        experiment=experiment,
        context=context,
        final_training_input=inputs,
        final_training_target=targets,
        completed_iterations=3,
        elapsed_seconds=0.3,
    )

    assert result == Path("pipeline-result.pt")
    assert capsys.readouterr().out == "rank0 time_per_iter_ms: 100.000000000\n"
    assert captured["completed_iterations"] == 3
    assert captured["parameter_count"] == sum(
        parameter.numel() for parameter in experiment.model.parameters()
    )
    captured_inputs = captured["inputs"]
    captured_outputs = captured["outputs"]
    reference_outputs = captured["reference_outputs"]
    sensitivity_inputs = captured["sensitivity_inputs"]
    sensitivity_outputs = captured["sensitivity_outputs"]
    assert isinstance(captured_inputs, dict)
    assert isinstance(captured_outputs, dict)
    assert isinstance(reference_outputs, dict)
    assert isinstance(sensitivity_inputs, dict)
    assert isinstance(sensitivity_outputs, dict)
    assert captured_inputs["training_inputs"].shape == (8, 3, 3)
    assert captured_inputs["training_targets"].shape == (8, 3, 3)
    assert torch.equal(captured_inputs["training_inputs"][:, -1, :], inputs)
    assert torch.equal(captured_inputs["training_targets"][:, -1, :], targets)
    assert captured_outputs.keys() == set(PIPELINE_OUTPUT_NAMES)
    assert captured_outputs["prediction"].shape == targets.shape
    assert captured_outputs["elementwise_squared_error"].shape == targets.shape
    assert not torch.equal(captured_outputs["prediction"], initial_prediction)
    assert not torch.equal(reference_outputs["prediction"], initial_prediction)
    torch.testing.assert_close(
        captured_outputs["prediction"],
        reference_outputs["prediction"],
        rtol=1e-10,
        atol=1e-12,
    )
    torch.testing.assert_close(
        captured_outputs["elementwise_squared_error"],
        reference_outputs["elementwise_squared_error"],
        rtol=1e-10,
        atol=1e-12,
    )
    assert not torch.equal(
        captured_inputs["training_inputs"],
        sensitivity_inputs["training_inputs"],
    )
    assert not torch.equal(
        captured_outputs["prediction"],
        sensitivity_outputs["prediction"],
    )


def test_pipeline_producer_is_inert_without_child_request(monkeypatch) -> None:
    experiment = _cpu_experiment(schedule="gpipe")
    monkeypatch.setattr(pipeline_child_result, "child_result_requested", lambda: False)

    assert prepare_pipeline_child_result(experiment) is None
    assert (
        publish_pipeline_child_result(
            experiment=experiment,
            context=None,
            final_training_input=torch.empty(8, 3, dtype=torch.float64),
            final_training_target=torch.empty(8, 3, dtype=torch.float64),
            completed_iterations=1,
            elapsed_seconds=0.1,
        )
        is None
    )
