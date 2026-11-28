"""Regression checks for the matched ZeRO-1 and ZeRO-3 factory workload."""

from __future__ import annotations

import importlib

import pytest
import torch

from labs.train_distributed.training_utils.zero13_child_result import (
    ZERO13_BATCH_SIZE,
    ZERO13_GRAD_ACCUM,
    ZERO13_HIDDEN_SIZE,
    ZERO13_LEARNING_RATE,
    ZERO13_OUTPUT_TOLERANCE,
    ZERO13_PARAMETER_COUNT,
    ZERO13_TARGET_SCALE,
    Zero13TorchrunBenchmark,
    make_zero13_child_result_contract,
)
from labs.train_distributed.training_utils.zero13_training import (
    _assert_finite_prediction_response,
    _make_sensitivity_input,
    _populate_training_batch,
    _reference_update,
    _training_update,
    parse_zero13_args,
)

_FACTORIES = (
    ("baseline_zero1", "zero1", "baseline", "single"),
    ("optimized_zero1", "zero1", "optimized", "single"),
    ("baseline_zero1_multigpu", "zero1", "baseline", "multigpu"),
    ("optimized_zero1_multigpu", "zero1", "optimized", "multigpu"),
    ("baseline_zero3", "zero3", "baseline", "single"),
    ("optimized_zero3", "zero3", "optimized", "single"),
    ("baseline_zero3_multigpu", "zero3", "baseline", "multigpu"),
    ("optimized_zero3_multigpu", "zero3", "optimized", "multigpu"),
)


def _load_factory(module_name: str) -> Zero13TorchrunBenchmark:
    module = importlib.import_module(f"labs.train_distributed.{module_name}")
    benchmark = module.get_benchmark()
    assert isinstance(benchmark, Zero13TorchrunBenchmark)
    return benchmark


def _paired_arguments(benchmark: Zero13TorchrunBenchmark) -> dict[str, str]:
    arguments = benchmark._base_args
    assert len(arguments) % 2 == 0
    return dict(zip(arguments[::2], arguments[1::2], strict=True))


@pytest.mark.parametrize("family", ("zero1", "zero3"))
@pytest.mark.parametrize("multigpu", (False, True))
def test_zero13_contract_covers_complete_actual_final_batch(family, multigpu):
    contract = make_zero13_child_result_contract(
        family=family,
        multigpu=multigpu,
    )

    contract.validate()
    assert contract.input_names == ("x", "y")
    assert contract.output_names == ("prediction", "loss")
    assert contract.per_rank_batch_size == ZERO13_BATCH_SIZE
    assert contract.parameter_count == ZERO13_PARAMETER_COUNT
    assert contract.precision_flags.to_dict() == {
        "fp16": False,
        "bf16": False,
        "fp8": False,
        "tf32": False,
    }
    assert contract.output_tolerance == ZERO13_OUTPUT_TOLERANCE == (1.0e-5, 1.0e-6)
    assert contract.independent_reference == (
        "separately-instantiated-dense-fp32-adamw-"
        "input-derived-target-full-training-replay"
    )
    assert contract.profile.endswith("-actual-training-v2")
    assert contract.max_rank_payload_bytes == 1024 * 1024 * 1024
    if multigpu:
        assert contract.collective_type == "distributed-training"
        assert contract.collective_algorithm
    else:
        assert contract.collective_type is None
        assert contract.collective_algorithm is None


def test_zero13_parameter_count_is_the_complete_seven_linear_model():
    expected = 7 * (ZERO13_HIDDEN_SIZE * ZERO13_HIDDEN_SIZE + ZERO13_HIDDEN_SIZE)
    assert ZERO13_PARAMETER_COUNT == expected == 700_070_000


def test_zero13_uses_the_proven_stable_rate_and_input_derived_target():
    assert ZERO13_LEARNING_RATE == 1.0e-4
    assert ZERO13_TARGET_SCALE == 0.25


def test_zero13_training_batch_has_an_exact_input_derived_target():
    generator = torch.Generator().manual_seed(17)
    x = torch.empty(3, 4)
    y = torch.empty_like(x)

    _populate_training_batch(x, y, generator)

    torch.testing.assert_close(y, x * ZERO13_TARGET_SCALE, rtol=0.0, atol=0.0)


def test_zero13_actual_and_reference_updates_share_the_target_policy():
    actual_model = torch.nn.Linear(4, 4)
    actual_optimizer = torch.optim.SGD(actual_model.parameters(), lr=1.0e-3)
    actual_x = torch.empty(3, 4)
    actual_y = torch.empty_like(actual_x)
    _training_update(
        actual_model,
        actual_optimizer,
        actual_x,
        actual_y,
        torch.Generator().manual_seed(31),
        2,
    )

    reference_model = torch.nn.Linear(4, 4)
    reference_optimizer = torch.optim.SGD(reference_model.parameters(), lr=1.0e-3)
    reference_x = [torch.empty(3, 4), torch.empty(3, 4)]
    reference_y = [torch.empty_like(value) for value in reference_x]
    _reference_update(
        reference_model,
        reference_optimizer,
        reference_x,
        reference_y,
        [torch.Generator().manual_seed(41), torch.Generator().manual_seed(42)],
        2,
    )

    torch.testing.assert_close(
        actual_y,
        actual_x * ZERO13_TARGET_SCALE,
        rtol=0.0,
        atol=0.0,
    )
    for x, y in zip(reference_x, reference_y, strict=True):
        torch.testing.assert_close(y, x * ZERO13_TARGET_SCALE, rtol=0.0, atol=0.0)


def test_zero13_prediction_response_requires_finite_nonzero_change():
    primary = torch.tensor([1.0, 2.0])
    changed = torch.tensor([1.0, 2.25])

    assert _assert_finite_prediction_response(
        primary,
        changed,
        label="test",
    ) == pytest.approx(0.25)
    with pytest.raises(RuntimeError, match="input-insensitive"):
        _assert_finite_prediction_response(primary, primary.clone(), label="test")
    with pytest.raises(RuntimeError, match="non-finite"):
        _assert_finite_prediction_response(
            primary,
            torch.tensor([1.0, float("nan")]),
            label="test",
        )


def test_zero13_sensitivity_input_changes_the_complete_known_batch():
    original = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    changed = _make_sensitivity_input(original)

    torch.testing.assert_close(changed, original + 0.5, rtol=0.0, atol=0.0)
    assert changed.shape == original.shape
    assert changed.dtype == original.dtype
    assert changed.data_ptr() != original.data_ptr()


@pytest.mark.parametrize("module_name,family,mode,variant", _FACTORIES)
def test_zero13_factories_use_one_fixed_actual_training_loop(
    module_name,
    family,
    mode,
    variant,
):
    benchmark = _load_factory(module_name)
    arguments = _paired_arguments(benchmark)

    assert benchmark._zero13_family == family
    assert benchmark._zero13_mode == mode
    assert benchmark._zero13_variant == variant
    assert benchmark._script_path.name == f"{family}.py"
    assert arguments == {
        "--mode": mode,
        "--variant": variant,
        "--batch-size": str(ZERO13_BATCH_SIZE),
        "--hidden-size": str(ZERO13_HIDDEN_SIZE),
        "--grad-accum": str(ZERO13_GRAD_ACCUM),
        "--learning-rate": str(ZERO13_LEARNING_RATE),
    }
    assert benchmark._config_arg_map == {"iterations": "--steps"}
    assert benchmark._child_result_contract.output_names == ("prediction", "loss")


@pytest.mark.parametrize("family", ("zero1", "zero3"))
def test_zero13_pair_differs_only_by_mode_for_each_topology(family):
    for variant in ("single", "multigpu"):
        suffix = "" if variant == "single" else "_multigpu"
        baseline = _paired_arguments(_load_factory(f"baseline_{family}{suffix}"))
        optimized = _paired_arguments(_load_factory(f"optimized_{family}{suffix}"))

        assert baseline.pop("--mode") == "baseline"
        assert optimized.pop("--mode") == "optimized"
        assert baseline == optimized


@pytest.mark.parametrize("module_name", ("baseline_zero1", "baseline_zero3"))
@pytest.mark.parametrize(
    "override",
    (
        ["--hidden-size", "8"],
        ["--batch-size=1"],
        ["--grad-accum", "2"],
        ["--learning-rate", "0.1"],
        ["--mode", "optimized"],
        ["--variant", "multigpu"],
        ["--seed", "7"],
        ["--compile"],
    ),
)
def test_zero13_factories_reject_workload_changing_overrides(module_name, override):
    benchmark = _load_factory(module_name)
    config = benchmark.get_config()
    config.iterations = 1
    config.target_extra_args = {benchmark._target_label: override}

    with pytest.raises(RuntimeError, match="reserved control"):
        benchmark.get_torchrun_spec(config)


@pytest.mark.parametrize("family", ("zero1", "zero3"))
def test_zero13_direct_parser_retains_bounded_standalone_controls(family):
    args = parse_zero13_args(
        family=family,
        argv=[
            "--mode", "baseline",
            "--variant", "single",
            "--steps", "2",
            "--hidden-size", "8",
            "--batch-size", "3",
            "--grad-accum", "2",
            "--learning-rate", "0.01",
            "--seed", "9",
        ],
    )

    assert vars(args) == {
        "mode": "baseline",
        "variant": "single",
        "steps": 2,
        "hidden_size": 8,
        "batch_size": 3,
        "grad_accum": 2,
        "learning_rate": 0.01,
        "seed": 9,
        "compile": False,
    }


@pytest.mark.parametrize("module_name,_,__,___", _FACTORIES)
def test_zero13_standalone_memory_demo_entry_points_remain_available(
    module_name,
    _,
    __,
    ___,
):
    module = importlib.import_module(f"labs.train_distributed.{module_name}")
    assert callable(module.main)
