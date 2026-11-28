from __future__ import annotations

import ast
from pathlib import Path

import pytest


CODE_ROOT = Path(__file__).resolve().parents[1]

PAIRS = {
    "matmul_tcgen05_epilogue": {
        "inputs": {"A", "B", "bias"},
        "shape_receipt": ("self.M = 2048", "self.N = 2048", "self.K = 64"),
        "tolerance": "output_tolerance=(1e-2, 1e-2)",
    },
    "matmul_tcgen05_pipelined": {
        "inputs": {"A", "B"},
        "shape_receipt": ("self.n = 12288",),
        "tolerance": "output_tolerance=(5e-2, 5e-2)",
    },
    "matmul_tcgen05_vs_cublas": {
        "inputs": {"A", "B"},
        "shape_receipt": ("self.n = 8192",),
        "tolerance": "output_tolerance=(5e-2, 5e-2)",
    },
    "persistent_matmul_tma": {
        "inputs": {"A", "B"},
        "shape_receipt": ("M: int = 4096", "N: int = 4096", "K: int = 4096"),
        "tolerance": "output_tolerance=(0.05, 0.05)",
    },
}


def _source(arm: str, pair: str) -> str:
    return (CODE_ROOT / "ch10" / f"{arm}_{pair}.py").read_text(encoding="utf-8")


def _verification_call(source: str) -> ast.Call:
    tree = ast.parse(source)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_set_verification_payload"
    ]
    assert len(calls) == 1
    return calls[0]


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("arm", ("baseline", "optimized"))
def test_gemm_verification_captures_complete_output_and_inputs(pair: str, arm: str) -> None:
    source = _source(arm, pair)
    call = _verification_call(source)
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}

    assert ast.unparse(keywords["output"]) == "self.output"
    assert isinstance(keywords["inputs"], ast.Dict)
    input_names = {
        ast.literal_eval(key)
        for key in keywords["inputs"].keys
        if key is not None
    }
    assert input_names == PAIRS[pair]["inputs"]
    assert "_verify_output_buffer" not in source
    assert "output_slice" not in source


@pytest.mark.parametrize("pair", PAIRS)
def test_gemm_pair_preserves_shape_accuracy_and_timing_contract(pair: str) -> None:
    baseline = _source("baseline", pair)
    optimized = _source("optimized", pair)
    contract = PAIRS[pair]

    for receipt in contract["shape_receipt"]:
        assert receipt in baseline
        assert receipt in optimized
    assert contract["tolerance"] in baseline
    assert contract["tolerance"] in optimized
    assert "BenchmarkConfig(iterations=20, warmup=5)" in baseline
    assert "BenchmarkConfig(iterations=20, warmup=5)" in optimized
