"""Sampling contracts for complete vocabulary projection and tiled reduction."""

import math

import numpy as np
import pytest
import torch

from ch15.lm_head_sampling import (
    IndexedGumbel,
    SamplingResult,
    materialized_lm_head_sample,
    tiled_lm_head_sample,
)

_SAMPLING_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device"),
    ),
]
_NEXT_FLOAT_ABOVE_HALF = math.nextafter(0.5, math.inf)


def _zeros(rows, start, stop):
    return torch.zeros(rows, stop - start, dtype=torch.float64)


def _inputs(dtype=torch.float64):
    hidden = torch.tensor([[1, -0.5, 2], [0.25, 1, -1], [2, 0, 0.5]], dtype=dtype)
    weight = torch.tensor(
        [
            [1, 0, -1],
            [0, 2, 0.5],
            [-1, 1, 0],
            [2, -0.5, 1],
            [0.25, 1, 2],
            [-2, 0.5, 1],
            [1, 1, -0.25],
        ],
        dtype=dtype,
    )
    return hidden, weight


def _sample(mode, hidden, weight, *, noise=_zeros, tile_size=3, **kwargs):
    if mode == "materialized":
        return materialized_lm_head_sample(hidden, weight, noise=noise, **kwargs)
    return tiled_lm_head_sample(hidden, weight, tile_size=tile_size, noise=noise, **kwargs)


def _expected(hidden, weight, perturbations, *, temperature=1.0, allowed=None, bias=None):
    scores = (hidden @ weight.T).to(torch.float64)
    if bias is not None:
        scores = scores + bias.to(torch.float64)
    scores = scores / temperature + perturbations.to(torch.float64)
    if allowed is not None:
        scores = scores.masked_fill(~allowed, -torch.inf)
    return scores.max(dim=1)


def _assert_result(result, expected, *, rows, projection_elements, tiles):
    expected_scores, expected_ids = expected
    assert isinstance(result, SamplingResult)
    assert result.token_ids.shape == result.perturbed_scores.shape == (rows,)
    assert result.token_ids.dtype == torch.long
    assert result.perturbed_scores.dtype == torch.float64
    assert result.token_ids.device.type == result.perturbed_scores.device.type == "cpu"
    torch.testing.assert_close(result.token_ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(result.perturbed_scores, expected_scores, rtol=0, atol=0)
    assert result.largest_projection_elements == projection_elements
    assert result.tiles == tiles


def test_indexed_gumbels_match_the_coordinate_keyed_philox_mapping():
    seed, draw_id, rows, start, stop = 731, 19, 3, 3, 14
    expected = []
    for row in range(rows):
        philox = np.random.Philox(
            counter=np.array([start // 4, row, draw_id, 0], dtype=np.uint64),
            key=np.array([seed, 0], dtype=np.uint64),
        )
        raw = philox.random_raw(stop - start + start % 4)[start % 4 :]
        uniform = ((raw >> 12).astype(np.float64) + 0.5) * 2.0**-52
        assert np.all((uniform > 0) & (uniform < 1))
        expected.append(-np.log(-np.log(uniform)))
    actual = IndexedGumbel(seed, draw_id)(rows, start, stop)
    assert actual.dtype == torch.float64 and actual.device.type == "cpu"
    torch.testing.assert_close(actual, torch.from_numpy(np.stack(expected)), rtol=0, atol=0)


def test_indexed_gumbels_match_a_philox_known_answer():
    # Independent Philox4x64-10 results for key [0, 0] and counters [1, 0, 0, 0]
    # and [2, 0, 0, 0], transformed to Gumbels in lane order.
    expected = [-0.7859067841514997, 0.5586754626449686, 0.3733862877981871, -0.2480733735511867]
    assert IndexedGumbel(0)(1, 2, 6).tolist()[0] == pytest.approx(expected, rel=0, abs=1e-14)


def test_indexed_gumbels_reject_a_range_that_carries_into_the_row_counter():
    noise = IndexedGumbel(731, draw_id=19)
    stop = 4 * (2**64 - 1)
    whole = noise(2, stop - 5, stop)
    assert whole.shape == (2, 5) and torch.isfinite(whole).all()
    torch.testing.assert_close(noise(2, stop - 2, stop), whole[:, -2:], rtol=0, atol=0)
    with pytest.raises(ValueError, match="vocabulary block"):
        noise(2, stop - 2, stop + 1)
    with pytest.raises(ValueError, match="vocabulary block"):
        noise(2, stop, stop + 1)


@pytest.mark.parametrize("start,stop,tile_width", [(0, 29, 1), (1, 24, 3), (7, 38, 6)])
def test_indexed_gumbels_are_state_free_and_partition_independent(start, stop, tile_width):
    noise = IndexedGumbel(907, draw_id=31)
    whole = noise(4, start, stop)
    pieces = [
        noise(4, left, min(left + tile_width, stop)) for left in range(start, stop, tile_width)
    ]
    torch.testing.assert_close(torch.cat(pieces, dim=1), whole, rtol=0, atol=0)
    noise(2, 11, 22)
    torch.testing.assert_close(noise(4, start, stop), whole, rtol=0, atol=0)
    torch.testing.assert_close(noise(6, start, stop)[:4], whole, rtol=0, atol=0)
    assert not torch.equal(IndexedGumbel(908, 31)(4, start, stop), whole)
    assert not torch.equal(IndexedGumbel(907, 32)(4, start, stop), whole)
    assert not torch.equal(whole[0], whole[1])
    uniform = torch.exp(-torch.exp(-whole))
    assert torch.isfinite(whole).all()
    assert ((uniform > 0) & (uniform < 1)).all()


def test_noise_and_both_sampling_paths_leave_global_rngs_untouched():
    hidden, weight = _inputs()
    torch_before = torch.get_rng_state().clone()
    numpy_before = np.random.get_state()
    noise = IndexedGumbel(1049, draw_id=7)
    noise(3, 2, 19)
    materialized_lm_head_sample(hidden, weight, noise=noise)
    tiled_lm_head_sample(hidden, weight, noise=noise, tile_size=2)
    assert torch.equal(torch.get_rng_state(), torch_before)
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("tile_size", [1, 2, 3, 7, 11])
def test_complete_categorical_draw_matches_direct_projection_with_uneven_tiles(dtype, tile_size):
    hidden, weight = _inputs(dtype)
    noise = IndexedGumbel(605, draw_id=4)
    expected = _expected(hidden, weight, noise(3, 0, 7))
    _assert_result(
        materialized_lm_head_sample(hidden, weight, noise=noise),
        expected,
        rows=3,
        projection_elements=21,
        tiles=1,
    )
    _assert_result(
        tiled_lm_head_sample(hidden, weight, noise=noise, tile_size=tile_size),
        expected,
        rows=3,
        projection_elements=3 * min(7, tile_size),
        tiles=math.ceil(7 / tile_size),
    )


def test_noncontiguous_inputs_bias_temperature_and_mask_match_full_expected_output():
    hidden, weight = (tensor.T.contiguous().T for tensor in _inputs())
    bias_storage = torch.tensor(
        [0.5, 99, -1, 99, 2, 99, 0, 99, -0.5, 99, 1.5, 99, 0.25, 99], dtype=torch.float64
    )
    bias = bias_storage[::2]
    allowed_storage = torch.zeros(3, 14, dtype=torch.bool)
    allowed = allowed_storage[:, ::2]
    allowed[0, [0, 2, 4, 5]] = True
    allowed[1, [1, 3, 4, 6]] = True
    allowed[2, 6] = True
    assert not hidden.is_contiguous() and not weight.is_contiguous()
    assert not bias.is_contiguous() and not allowed.is_contiguous()
    noise = IndexedGumbel(431, draw_id=2)
    expected = _expected(
        hidden, weight, noise(3, 0, 7), bias=bias, temperature=0.5, allowed=allowed
    )
    before = [tensor.clone() for tensor in (hidden, weight, bias, allowed)]
    for mode in ("materialized", "tiled"):
        result = _sample(
            mode, hidden, weight, noise=noise, bias=bias, temperature=0.5, allowed=allowed
        )
        _assert_result(
            result,
            expected,
            rows=3,
            projection_elements=21 if mode == "materialized" else 9,
            tiles=1 if mode == "materialized" else 3,
        )
        assert allowed[torch.arange(3), result.token_ids].all()
    for actual, original in zip((hidden, weight, bias, allowed), before, strict=True):
        assert torch.equal(actual, original)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize(
    "noise_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_ties_choose_smallest_allowed_global_id_across_tiles(mode, noise_dtype):
    hidden = torch.zeros(2, 3, dtype=torch.float64)
    weight = torch.ones(9, 3, dtype=torch.float64)
    allowed = torch.zeros(2, 9, dtype=torch.bool)
    allowed[0, [2, 5, 8]] = True
    allowed[1, [3, 7]] = True
    result = _sample(
        mode,
        hidden,
        weight,
        allowed=allowed,
        noise=lambda rows, start, stop: torch.zeros(rows, stop - start, dtype=noise_dtype),
    )
    assert torch.equal(result.token_ids, torch.tensor([2, 3]))
    assert torch.equal(result.perturbed_scores, torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
def test_controlled_noise_can_select_every_token_including_the_lowest_logit(mode):
    hidden = torch.ones(7, 1, dtype=torch.float64)
    weight = torch.arange(7, dtype=torch.float64).reshape(7, 1)
    perturbations = torch.eye(7, dtype=torch.float64) * 100

    def noise(rows, start, stop):
        return perturbations[:, start:stop]

    expected = _expected(hidden, weight, perturbations)
    result = _sample(mode, hidden, weight, noise=noise)
    _assert_result(
        result,
        expected,
        rows=7,
        projection_elements=49 if mode == "materialized" else 21,
        tiles=1 if mode == "materialized" else 3,
    )
    assert torch.equal(result.token_ids, torch.arange(7))


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
def test_mask_excludes_largest_perturbation_and_zero_projection_uses_noise(mode):
    hidden = torch.zeros(2, 2, dtype=torch.float64)
    weight = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.float64)
    perturbations = torch.tensor([[100, 1, 5, 2], [0, 9, 1, 200]], dtype=torch.float64)
    allowed = torch.tensor([[False, True, True, True], [True, True, True, False]])
    result = _sample(
        mode,
        hidden,
        weight,
        allowed=allowed,
        noise=lambda rows, start, stop: perturbations[:, start:stop],
    )
    _assert_result(
        result,
        _expected(hidden, weight, perturbations, allowed=allowed),
        rows=2,
        projection_elements=8 if mode == "materialized" else 6,
        tiles=1 if mode == "materialized" else 2,
    )
    assert torch.equal(result.token_ids, torch.tensor([2, 1]))


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("device", _SAMPLING_DEVICES)
@pytest.mark.parametrize("logit,temperature", [(1e20, 1.0), (3.0, 1e-20)])
def test_shared_logit_preserves_noise_order_and_ties(mode, device, logit, temperature):
    hidden = torch.tensor([[1], [1], [1], [-1]], dtype=torch.float64, device=device)
    weight = torch.full((7, 1), logit, dtype=torch.float64, device=device)
    perturbations = torch.tensor(
        [
            [0, 4, 2, 0, 1, 0, 1000],
            [0, 4, 2, 0, 6, 0, 1000],
            [1000, 4, 4, 0, 4, 0, 0],
            [0, 4, 2, 0, 4, 0, 6],
        ],
        dtype=torch.float64,
    )
    allowed = torch.ones(4, 7, dtype=torch.bool, device=device)
    allowed[:2, 6] = False
    allowed[2, 0] = False
    result = _sample(
        mode,
        hidden,
        weight,
        noise=lambda rows, start, stop: perturbations[:, start:stop],
        temperature=temperature,
        allowed=allowed,
    )
    assert result.token_ids.tolist() == [1, 4, 1, 6]
    absolute = logit / temperature
    assert result.perturbed_scores.tolist() == pytest.approx(
        [absolute] * 3 + [-absolute], rel=1e-15
    )


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("device", _SAMPLING_DEVICES)
@pytest.mark.parametrize(
    "logits,noise_values,expected_ids,expected_scores,tile_size",
    [
        pytest.param(
            [4, 0, 0, 0],
            [[-5, 0.5, _NEXT_FLOAT_ABOVE_HALF, -1], [-3.5, -1, -1, _NEXT_FLOAT_ABOVE_HALF]],
            [2, 3],
            [_NEXT_FLOAT_ABOVE_HALF] * 2,
            3,
            id="adjacent-floats",
        ),
        pytest.param([1e20, 1, 2], [[-1e20, 0, 0]], [2], [2.0], 2, id="cancellation"),
        pytest.param(
            [0, 2**-55, 2**-55],
            [[1, 1, 0], [1, 0, 1]],
            [1, 2],
            [1.0, 1.0],
            2,
            id="noise-dominates",
        ),
    ],
)
def test_near_ties_and_cancellation_keep_the_correct_winner(
    mode, device, logits, noise_values, expected_ids, expected_scores, tile_size
):
    hidden = torch.ones(len(noise_values), 1, dtype=torch.float64, device=device)
    weight = torch.tensor(logits, dtype=torch.float64, device=device)[:, None]
    perturbations = torch.tensor(noise_values, dtype=torch.float64)
    result = _sample(
        mode,
        hidden,
        weight,
        noise=lambda rows, start, stop: perturbations[:, start:stop],
        tile_size=tile_size,
    )
    assert result.token_ids.tolist() == expected_ids
    assert result.perturbed_scores.tolist() == expected_scores


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("device", _SAMPLING_DEVICES)
@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_extreme_opposite_logits_can_have_finite_winning_scores(mode, device, temperature):
    hidden = torch.ones(2, 1, dtype=torch.float64, device=device)
    weight = torch.tensor(
        [[1e308], [-1e308], [0], [-1e308], [1e308]], dtype=torch.float64, device=device
    )
    scaled = 1e308 / temperature
    target = 5e307
    perturbations = torch.tensor(
        [
            [-scaled - target, scaled, 0, scaled + target, -scaled - target],
            [-scaled - target, scaled, 0, scaled, target - scaled],
        ],
        dtype=torch.float64,
    )
    result = _sample(
        mode,
        hidden,
        weight,
        noise=lambda rows, start, stop: perturbations[:, start:stop],
        temperature=temperature,
    )
    assert result.token_ids.tolist() == [3, 4]
    assert result.perturbed_scores.tolist() == pytest.approx([target, target], rel=1e-15)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("device", _SAMPLING_DEVICES)
def test_active_autocast_preserves_float32_projection(mode, device):
    hidden = torch.ones(1, 1, dtype=torch.float32, device=device)
    winning_logit = 1.0 + 2**-12
    weight = torch.tensor(
        [[1.0], [0.0], [0.0], [winning_logit]], dtype=torch.float32, device=device
    )
    autocast_dtype = torch.float16 if device == "cuda" else torch.bfloat16
    with torch.autocast(device_type=device, dtype=autocast_dtype):
        result = _sample(mode, hidden, weight)
    assert result.token_ids.tolist() == [3]
    assert result.perturbed_scores.tolist() == [winning_logit]


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
def test_sampling_distribution_sanity_matches_known_categorical_probabilities(mode):
    """Check a fixed sampling workload, not model generation quality or a proof."""
    rows = 4096
    logits = torch.tensor([-1.0, 0.0, 1.0, 2.0], dtype=torch.float64)
    hidden = torch.ones(rows, 1, dtype=torch.float64)
    weight = logits[:, None]
    temperature = 0.75
    result = _sample(
        mode, hidden, weight, noise=IndexedGumbel(1907, draw_id=11), temperature=temperature
    )
    expected = torch.softmax(logits / temperature, dim=0)
    frequencies = torch.bincount(result.token_ids, minlength=4).to(torch.float64) / rows
    # Hoeffding plus a union bound over four categories gives this simultaneous
    # tolerance at failure probability 1e-6 for independent categorical draws.
    tolerance = math.sqrt(math.log(2 * logits.numel() / 1e-6) / (2 * rows))
    assert torch.all(torch.abs(frequencies - expected) <= tolerance), (
        frequencies,
        expected,
        tolerance,
    )


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize(
    "shapes",
    [
        ((3,), (7, 3)),
        ((1, 1, 3), (7, 3)),
        ((3, 3), (7,)),
        ((3, 3), (1, 7, 3)),
        ((0, 3), (7, 3)),
        ((3, 0), (7, 0)),
        ((3, 3), (0, 3)),
        ((3, 3), (7, 4)),
    ],
)
def test_rejects_bad_or_empty_projection_dimensions(mode, shapes):
    hidden, weight = (torch.zeros(shape, dtype=torch.float64) for shape in shapes)
    with pytest.raises(ValueError):
        _sample(mode, hidden, weight)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize(
    "dtype", [torch.int64, torch.bool, torch.float16, torch.bfloat16, torch.complex64]
)
def test_rejects_unsupported_projection_dtypes(mode, dtype):
    hidden, weight = (tensor.to(dtype) for tensor in _inputs())
    with pytest.raises(TypeError):
        _sample(mode, hidden, weight)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
def test_rejects_mismatched_projection_dtypes(mode):
    hidden, weight = _inputs()
    with pytest.raises(TypeError):
        _sample(mode, hidden.float(), weight)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize(
    "temperature", [0, -1, float("inf"), -float("inf"), float("nan"), True, "1", [1]]
)
def test_rejects_nonpositive_nonfinite_or_nonscalar_temperature(mode, temperature):
    with pytest.raises(ValueError):
        _sample(mode, *_inputs(), temperature=temperature)


@pytest.mark.parametrize("tile_size", [0, -2, True, False, 2.0, "2", None])
def test_rejects_invalid_tile_size(tile_size):
    with pytest.raises(ValueError):
        tiled_lm_head_sample(*_inputs(), noise=_zeros, tile_size=tile_size)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize(
    "case", ["mask-shape", "mask-dtype", "masked-row", "bias-shape", "bias-dtype"]
)
def test_rejects_invalid_mask_or_bias(mode, case):
    hidden, weight = _inputs()
    kwargs = {}
    if case == "mask-shape":
        kwargs["allowed"] = torch.ones(3, 6, dtype=torch.bool)
    elif case == "mask-dtype":
        kwargs["allowed"] = torch.ones(3, 7)
    elif case == "masked-row":
        kwargs["allowed"] = torch.ones(3, 7, dtype=torch.bool)
        kwargs["allowed"][1] = False
    elif case == "bias-shape":
        kwargs["bias"] = torch.ones(1, 7, dtype=torch.float64)
    else:
        kwargs["bias"] = torch.ones(7, dtype=torch.float32)
    with pytest.raises((ValueError, TypeError)):
        _sample(mode, hidden, weight, **kwargs)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize(
    "bad_noise",
    ["shape", "rank", "integer", "bool", "complex", "nan", "infinity", "non-tensor", "meta"],
)
def test_rejects_invalid_noise_results(mode, bad_noise):
    def noise(rows, start, stop):
        width = stop - start
        if bad_noise == "shape":
            return torch.zeros(rows, width + 1, dtype=torch.float64)
        if bad_noise == "rank":
            return torch.zeros(rows * width, dtype=torch.float64)
        if bad_noise == "non-tensor":
            return np.zeros((rows, width))
        if bad_noise == "meta":
            return torch.empty(rows, width, device="meta")
        if bad_noise in ("nan", "infinity"):
            values = torch.zeros(rows, width, dtype=torch.float64)
            values[-1, -1] = float("nan") if bad_noise == "nan" else float("inf")
            return values
        dtype = {"integer": torch.int64, "bool": torch.bool, "complex": torch.complex64}[bad_noise]
        return torch.zeros(rows, width, dtype=dtype)

    with pytest.raises((ValueError, TypeError)):
        _sample(mode, *_inputs(), noise=noise)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_tiled_path_rejects_bad_noise_in_the_last_uneven_tile(value):
    def noise(rows, start, stop):
        values = torch.zeros(rows, stop - start, dtype=torch.float64)
        if start == 6:
            values[-1, -1] = value
        return values

    with pytest.raises(ValueError):
        tiled_lm_head_sample(*_inputs(), tile_size=3, noise=noise)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("field", ["hidden", "weight", "bias"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_rejects_nonfinite_projection_inputs(mode, field, value):
    hidden, weight = _inputs()
    bias = torch.zeros(7, dtype=torch.float64)
    tensor = {"hidden": hidden, "weight": weight, "bias": bias}[field]
    tensor.reshape(-1)[-1] = value
    with pytest.raises(ValueError):
        _sample(mode, hidden, weight, bias=bias)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rejects_projection_overflow_even_for_a_masked_token(mode, dtype):
    hidden = torch.tensor([[torch.finfo(dtype).max]], dtype=dtype)
    weight = torch.tensor([[2], [0]], dtype=dtype)
    with pytest.raises(ValueError):
        _sample(mode, hidden, weight, allowed=torch.tensor([[False, True]]))


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("cause", ["bias", "temperature", "noise"])
def test_rejects_overflow_in_transformed_scores(mode, cause):
    hidden = torch.tensor([[1e308]], dtype=torch.float64)
    weight = torch.ones(1, 1, dtype=torch.float64)
    kwargs = {}
    if cause == "bias":
        kwargs["bias"] = torch.tensor([1e308], dtype=torch.float64)
    elif cause == "temperature":
        kwargs["temperature"] = 1e-100
    else:
        kwargs["noise"] = lambda rows, start, stop: torch.full(
            (rows, stop - start), 1e308, dtype=torch.float64
        )
    with pytest.raises(ValueError):
        _sample(mode, hidden, weight, **kwargs)


@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("field", ["hidden", "weight", "allowed", "bias"])
def test_projection_contract_rejects_real_meta_tensors(mode, field):
    hidden, weight = _inputs()
    kwargs = {}
    if field == "hidden":
        hidden = hidden.to("meta")
    elif field == "weight":
        weight = weight.to("meta")
    elif field == "allowed":
        kwargs["allowed"] = torch.empty(3, 7, device="meta", dtype=torch.bool)
    else:
        kwargs["bias"] = torch.empty(7, device="meta", dtype=torch.float64)
    with pytest.raises((ValueError, TypeError)):
        _sample(mode, hidden, weight, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
@pytest.mark.parametrize("mode", ["materialized", "tiled"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_sampling_matches_independent_cpu_oracle(mode, dtype):
    hidden, weight = _inputs(dtype)
    allowed = torch.tensor(
        [
            [True, True, False, False, True, True, False],
            [False, False, False, False, False, False, True],
            [False, False, True, True, False, True, False],
        ]
    )
    bias = torch.tensor([0.5, 0, -1, 1, 0, 1.25, 0.25], dtype=dtype)
    noise = IndexedGumbel(431, draw_id=2)
    expected_scores, expected_ids = _expected(
        hidden, weight, noise(3, 0, 7), bias=bias, temperature=0.5, allowed=allowed
    )
    result = _sample(
        mode,
        hidden.cuda(),
        weight.cuda(),
        noise=noise,
        bias=bias.cuda(),
        temperature=0.5,
        allowed=allowed.cuda(),
    )
    assert result.token_ids.is_cuda and result.perturbed_scores.is_cuda
    torch.testing.assert_close(result.token_ids.cpu(), expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        result.perturbed_scores.cpu(), expected_scores, rtol=1e-12, atol=1e-12
    )
    assert (result.largest_projection_elements, result.tiles) == (
        (21, 1) if mode == "materialized" else (9, 3)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
def test_cuda_tiled_sampler_keeps_smallest_allowed_id_on_ties():
    hidden = torch.zeros(2, 3, dtype=torch.float64, device="cuda")
    weight = torch.ones(7, 3, dtype=torch.float64, device="cuda")
    allowed = torch.zeros(2, 7, dtype=torch.bool, device="cuda")
    allowed[0, [1, 4, 6]] = True
    allowed[1, [4, 6]] = True

    def noise(rows, start, stop):
        return torch.zeros(rows, stop - start, dtype=torch.float64, device=hidden.device)

    result = tiled_lm_head_sample(hidden, weight, tile_size=3, noise=noise, allowed=allowed)
    assert result.token_ids.tolist() == [1, 4]
    assert result.perturbed_scores.tolist() == [0.0, 0.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
@pytest.mark.parametrize(
    "field,error", [("weight", ValueError), ("allowed", TypeError), ("bias", TypeError)]
)
def test_cuda_sampler_rejects_mixed_projection_devices(field, error):
    hidden, weight = _inputs()
    inputs = {
        "hidden": hidden.cuda(),
        "weight": weight.cuda(),
        "allowed": torch.ones(3, 7, dtype=torch.bool, device="cuda"),
        "bias": torch.zeros(7, dtype=torch.float64, device="cuda"),
    }
    inputs[field] = inputs[field].cpu()
    with pytest.raises(error, match="device"):
        tiled_lm_head_sample(**inputs, noise=_zeros, tile_size=3)
