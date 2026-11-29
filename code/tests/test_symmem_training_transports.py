from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ch04 import symmetric_memory_training_advanced as training
from labs.train_distributed.training_utils import symmem_child_result

CODE_ROOT = Path(__file__).resolve().parents[1]
CHILD = CODE_ROOT / "ch04" / "symmetric_memory_training_advanced.py"


@pytest.mark.parametrize(
    ("baseline_module", "optimized_module", "steps", "target"),
    [
        (
            "labs.train_distributed.baseline_symmem_training",
            "labs.train_distributed.optimized_symmem_training",
            "120",
            "labs/train_distributed:symmem_training",
        ),
        (
            "labs.train_distributed.baseline_symmem_training_multigpu",
            "labs.train_distributed.optimized_symmem_training_multigpu",
            "80",
            "labs/train_distributed:symmem_training_multigpu",
        ),
    ],
)
def test_symmem_factories_select_only_the_transport(
    baseline_module: str,
    optimized_module: str,
    steps: str,
    target: str,
) -> None:
    baseline = importlib.import_module(baseline_module).get_benchmark()
    optimized = importlib.import_module(optimized_module).get_benchmark()

    assert baseline._multi_gpu_required is True
    assert optimized._multi_gpu_required is True
    assert baseline._default_nproc_per_node == 2
    assert optimized._default_nproc_per_node == 2
    assert baseline._target_label == optimized._target_label == target
    assert baseline._script_path.resolve() == optimized._script_path.resolve() == CHILD

    assert "--allow-single-gpu" not in baseline._base_args
    assert "--allow-single-gpu" not in optimized._base_args
    assert "--disable-symmetric" not in baseline._base_args
    assert "--disable-symmetric" not in optimized._base_args

    baseline_args = list(baseline._base_args)
    optimized_args = list(optimized._base_args)
    baseline_transport = baseline_args.index("--transport") + 1
    optimized_transport = optimized_args.index("--transport") + 1
    assert baseline_args[baseline_transport] == "nccl-broadcast"
    assert optimized_args[optimized_transport] == "symmetric-memory"
    baseline_args[baseline_transport] = "TRANSPORT"
    optimized_args[optimized_transport] = "TRANSPORT"
    assert baseline_args == optimized_args
    assert "--steps" not in baseline_args
    assert "--seed" not in baseline_args
    assert baseline._config_arg_map == optimized._config_arg_map == {
        "iterations": "--steps",
        "seed": "--seed",
    }
    assert baseline._default_iterations == optimized._default_iterations == int(steps)
    assert baseline._child_result_contract == optimized._child_result_contract
    assert baseline._child_result_contract.input_names == ("probe_input",)
    assert baseline._child_result_contract.output_names == (
        "probe_output",
        "first_hidden",
        "parameter_digest",
    )
    assert baseline._child_result_contract.parameter_count == 269_222_400
    assert baseline._child_result_contract.output_tolerance == (0.0, 0.0)
    assert baseline._child_result_contract.collective_type == "parameter_broadcast"


def _run_child(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": str(CODE_ROOT),
        }
    )
    return subprocess.run(
        [sys.executable, str(CHILD), *args],
        cwd=CODE_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=20,
        check=False,
    )


def test_symmem_child_help_is_available_without_cuda() -> None:
    completed = _run_child("--help")

    assert completed.returncode == 0, completed.stdout
    assert "--transport {nccl-broadcast,symmetric-memory}" in completed.stdout
    assert "--allow-single-gpu" not in completed.stdout
    assert "--disable-symmetric" not in completed.stdout


@pytest.mark.parametrize("mode", ["async_grad", "lockfree"])
def test_unverified_gradient_demos_hold_before_distributed_setup(monkeypatch, capsys, mode) -> None:
    monkeypatch.setattr(sys, "argv", [str(CHILD), "--demo", mode])
    monkeypatch.setattr(
        training, "init_distributed",
        lambda **_: pytest.fail("An unverified gradient demo started distributed work"),
    )

    assert training.run_main_with_skip_status(training.main) == 3
    assert "peer gradient delivery" in capsys.readouterr().out


@pytest.mark.parametrize("demo", [training.demo_async_gradient_server, training.demo_lockfree_accumulation])
def test_direct_unverified_demo_cannot_start_distributed_setup(monkeypatch, demo) -> None:
    monkeypatch.setattr(
        training, "init_distributed",
        lambda **_: pytest.fail("An unverified gradient demo started distributed work"),
    )

    with pytest.raises(RuntimeError, match="SKIPPED: .* lacks verified peer gradient delivery"):
        demo()


def test_default_symmem_demo_uses_verified_optimizer_transport(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [str(CHILD)])
    calls = []
    monkeypatch.setattr(training, "demo_custom_optimizer", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(training.dist, "barrier", lambda: None)
    monkeypatch.setattr(training.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(training.dist, "is_initialized", lambda: False)

    assert training.run_main_with_skip_status(training.main) == 0
    assert calls[0]["transport"] == "symmetric-memory"


def test_zero_demo_uses_only_the_current_steps_gradient() -> None:
    trainer = object.__new__(training.ZeROStyleSymmetricMemoryTrainer)
    trainer.fsdp_model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        trainer.fsdp_model.weight.fill_(1.0)
    trainer.optimizer_state_buffers = {
        "weight_momentum": SimpleNamespace(buffer=torch.zeros(1, 1)),
    }

    trainer.training_step(torch.tensor([[2.0]]))
    trainer.training_step(torch.tensor([[3.0]]))

    torch.testing.assert_close(trainer.fsdp_model.weight.detach(), torch.tensor([[0.932]]))


def test_lockfree_prototype_averages_the_ready_peer_values(monkeypatch) -> None:
    accumulator = object.__new__(training.LockFreeGradientAccumulator)
    accumulator.world_size = 2
    accumulator.local_version = 1
    accumulator.accum_buffer = torch.tensor([2.0, 4.0])
    accumulator.sym_handle = SimpleNamespace(
        get_buffer=lambda peer: {1: torch.tensor([6.0, 10.0])}[peer],
    )
    monkeypatch.setattr(accumulator, "wait_all_versions", lambda *_: True)
    monkeypatch.setattr(training, "symmetric_memory_available", lambda: True)

    torch.testing.assert_close(accumulator.get_averaged(rank=0), torch.tensor([4.0, 7.0]))


def test_lockfree_prototype_rejects_missing_peer_version_receipt(monkeypatch) -> None:
    accumulator = object.__new__(training.LockFreeGradientAccumulator)
    accumulator.local_version = 1
    accumulator.sym_handle = SimpleNamespace(
        get_buffer=lambda _peer: pytest.fail("Read a gradient without a verified peer version"),
    )
    accumulator.version_handle = None
    monkeypatch.setattr(training, "symmetric_memory_available", lambda: True)
    monkeypatch.setattr(training.dist, "barrier", lambda: pytest.fail("Entered the fallback barrier"))

    with pytest.raises(RuntimeError, match="Peer version buffer is unavailable"):
        accumulator.get_averaged(rank=0)


@pytest.mark.parametrize("transport", ["nccl-broadcast", "symmetric-memory"])
def test_symmem_transports_report_explicit_cuda_capability_failure(transport: str) -> None:
    completed = _run_child(
        "--demo",
        "optimizer",
        "--transport",
        transport,
        "--steps",
        "1",
        "--batch-size",
        "1",
        "--hidden-dim",
        "2",
        "--output-dim",
        "1",
        "--optimizer-layers",
        "1",
    )

    assert completed.returncode == 3, completed.stdout
    assert completed.stdout.strip().startswith("SKIPPED:")
    assert "GPU" in completed.stdout or "CUDA" in completed.stdout


def test_removed_single_gpu_flag_is_rejected_by_the_parser() -> None:
    completed = _run_child("--demo", "optimizer", "--allow-single-gpu")

    assert completed.returncode == 2
    assert "unrecognized arguments: --allow-single-gpu" in completed.stdout


def test_transport_variants_share_the_exact_momentum_update() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = training._MomentumOptimizer([parameter], lr=0.1, world_size=2)

    parameter.grad = torch.tensor([0.5, -1.0])
    optimizer.step(rank=0)
    torch.testing.assert_close(optimizer.momentum_buffers[0], torch.tensor([0.5, -1.0]))
    torch.testing.assert_close(parameter, torch.tensor([0.95, -1.9]))

    parameter.grad = torch.tensor([1.0, 2.0])
    optimizer.step(rank=0)
    torch.testing.assert_close(optimizer.momentum_buffers[0], torch.tensor([1.45, 1.1]))
    torch.testing.assert_close(parameter, torch.tensor([0.805, -2.01]))


def test_optimizer_transport_comparison_uses_normalized_bounded_loss() -> None:
    outputs = torch.tensor([[1.0, -2.0]], requires_grad=True)

    loss = training._optimizer_training_loss(outputs, target=0.0)
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(2.5))
    torch.testing.assert_close(outputs.grad, torch.tensor([[1.0, -2.0]]))


def test_rank_local_update_and_digest_detect_missing_parameter_delivery() -> None:
    rank_zero = torch.nn.Linear(2, 1)
    rank_one = torch.nn.Linear(2, 1)
    rank_one.load_state_dict(rank_zero.state_dict())
    inputs = torch.zeros(1, 2)
    for rank, model in enumerate((rank_zero, rank_one)):
        optimizer = training._MomentumOptimizer(list(model.parameters()), lr=0.01, world_size=2)
        training._optimizer_training_loss(model(inputs), target=float(rank)).backward()
        optimizer.step(rank)

    reference = symmem_child_result._parameter_digest(rank_zero)
    assert not torch.equal(symmem_child_result._parameter_digest(rank_one), reference)
    rank_one.load_state_dict(rank_zero.state_dict())
    assert torch.equal(symmem_child_result._parameter_digest(rank_one), reference)


def test_symmem_child_reference_returns_full_exact_outputs() -> None:
    torch.manual_seed(42)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 4),
        torch.nn.ReLU(inplace=True),
        torch.nn.Linear(4, 2),
    )
    inputs = torch.randn(1, 4)
    changed_inputs = inputs.clone()
    changed_inputs[0, 0].add_(1.0)

    with torch.inference_mode():
        outputs = symmem_child_result._module_mlp_outputs(model, inputs)
        references = symmem_child_result._functional_mlp_outputs(model, inputs)
        changed_outputs = symmem_child_result._module_mlp_outputs(model, changed_inputs)

    assert outputs.keys() == references.keys() == {"probe_output", "first_hidden"}
    for name in outputs:
        torch.testing.assert_close(outputs[name], references[name], rtol=0.0, atol=0.0)
    assert not torch.equal(outputs["first_hidden"], changed_outputs["first_hidden"])


def test_nccl_baseline_broadcasts_every_updated_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    parameters = [
        torch.nn.Parameter(torch.tensor([1.0])),
        torch.nn.Parameter(torch.tensor([2.0, 3.0])),
    ]
    calls: list[tuple[torch.Tensor, int]] = []
    monkeypatch.setattr(training.dist, "broadcast", lambda tensor, src: calls.append((tensor, src)))
    optimizer = training.NCCLBroadcastOptimizer(parameters, lr=0.1, world_size=2)

    optimizer.synchronize_parameters(rank=1)

    assert [src for _, src in calls] == [0, 0]
    assert [tensor.data_ptr() for tensor, _ in calls] == [
        parameter.data_ptr() for parameter in parameters
    ]


def test_symmetric_transport_propagates_handle_creation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    def fail_strictly(_tensor: torch.Tensor, *, backend: str) -> None:
        assert backend == "CUDA"
        raise RuntimeError("strict symmetric handle creation failed")

    monkeypatch.setattr(training, "create_symmetric_memory_handle", fail_strictly)
    with pytest.raises(RuntimeError, match="strict symmetric handle creation failed"):
        training.SymmetricMemoryOptimizer([parameter], lr=0.1, world_size=2)


def test_symmetric_optimizer_refuses_callable_nvshmem_barrier(monkeypatch: pytest.MonkeyPatch) -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    def return_nvshmem_stub(_tensor: torch.Tensor, *, backend: str):
        assert backend == "CUDA"
        return SimpleNamespace(backend="NVSHMEM", barrier=lambda **kwargs: None)

    monkeypatch.setattr(training, "create_symmetric_memory_handle", return_nvshmem_stub)
    with pytest.raises(RuntimeError, match="requires the CUDA backend"):
        training.SymmetricMemoryOptimizer([parameter], lr=0.1, world_size=2)
