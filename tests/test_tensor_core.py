"""Tests of the tensor-core kernel that need no second implementation.

mach has one kernel. Its absolute accuracy is checked against PyMUST and vbeam (``tests/compare``) and,
across commits, by ``tools/tensor_core/tc_validate.py``. The tests here check what the result must not
depend on: the thread-block size, the number of passes, the order of the scan points, the ensemble
size, the stream, the device the arrays are on, and the precision.

Each condition is reached the way a caller reaches it. The block size follows the frame count (see
``choose_tiling`` in ``das_plan.cuh``): up to 32 frames, up to 64, up to 128, and more.
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
sys.path.insert(0, str(Path(__file__).parent))
from tensor_cases import GEOMETRIES, make_case  # noqa: E402

from mach.kernel import Precision, beamform  # noqa: E402

#: Relative RMS between two runs that differ only in summation order or data scaling.
BAR = 1e-5
#: ... between Precision.FP16 and Precision.FP32 on data that half precision cannot hold exactly.
FP16_BAR = 1e-3
#: A frame count for each block size, smallest block first.
FRAMES_PER_BLOCK_SIZE = (16, 48, 100, 200)


def _has_supported_gpu() -> bool:
    try:
        return cp.cuda.runtime.getDeviceCount() > 0 and int(cp.cuda.Device().compute_capability) >= 80
    except cp.cuda.runtime.CUDARuntimeError:
        return False


pytestmark = pytest.mark.skipif(not _has_supported_gpu(), reason="needs a CUDA GPU with compute capability >= 8.0")


def relative_rms(ref, got) -> float:
    return float(cp.linalg.norm(got - ref) / cp.linalg.norm(ref))


def assert_close(ref, got, bar: float = BAR) -> None:
    assert bool(cp.isfinite(got).all())
    assert float(cp.abs(ref).max()) > 0, "the case beamforms to nothing: it tests nothing"
    assert relative_rms(ref, got) <= bar


# ---- What the result must not depend on ------------------------------------------------------------


@pytest.mark.parametrize("batch_frames", FRAMES_PER_BLOCK_SIZE)
@pytest.mark.parametrize(("geometry", "samples_per_step"), [("matrix", 0.675), ("sector", 3.0)])
def test_every_block_size_agrees(geometry: str, samples_per_step: float, batch_frames: int):
    """Beamforming 400 frames at once gives the same as beamforming them in batches of any block size."""
    case = make_case(geometry, n_frames=400, samples_per_step=samples_per_step, n_depth=16)
    channel, *geometry_arrays = case.arrays(cp)
    ref = beamform(channel, *geometry_arrays, **case.kwargs)
    for first in range(0, 400, batch_frames):
        batch = cp.ascontiguousarray(channel[:, :, first : first + batch_frames])
        got = beamform(batch, *geometry_arrays, **case.kwargs)
        assert_close(ref[:, first : first + batch_frames], got)


def _available_device_bytes() -> int:
    """Device memory a call can still get: free, or held unused by the device's default memory pool."""
    runtime = cp.cuda.runtime
    pool = runtime.deviceGetDefaultMemPool(cp.cuda.Device().id)
    reserved = runtime.memPoolGetAttribute(pool, runtime.cudaMemPoolAttrReservedMemCurrent)
    used = runtime.memPoolGetAttribute(pool, runtime.cudaMemPoolAttrUsedMemCurrent)
    return cp.cuda.Device().mem_info[0] + reserved - used


def test_frames_in_several_passes_when_memory_is_short():
    """With too little device memory for all frames' packed samples, the call takes several passes.

    The packed samples take 4 bytes per element, sample and frame. The test fills the device until
    the 400 frames cannot fit at once, so the call can only succeed in passes.
    """
    case = make_case(n_frames=400, n_depth=64, n_elements=(64, 64))
    channel, *geometry_arrays = case.arrays(cp)
    ref = cp.concatenate(
        [
            beamform(cp.ascontiguousarray(channel[:, :, first : first + 100]), *geometry_arrays, **case.kwargs)
            for first in range(0, 400, 100)
        ],
        axis=1,
    )
    bytes_per_frame = 4 * channel.shape[0] * channel.shape[1]
    out = cp.zeros_like(ref)
    # Return what CuPy and the device's memory pool hold unused, so that the ballast decides what is left
    cp.get_default_memory_pool().free_all_blocks()
    runtime = cp.cuda.runtime
    runtime.memPoolTrimTo(runtime.deviceGetDefaultMemPool(cp.cuda.Device().id), 0)
    ballast = cp.cuda.alloc(cp.cuda.Device().mem_info[0] - 200 * bytes_per_frame)
    try:
        assert _available_device_bytes() < 400 * bytes_per_frame, "the device still has room for one pass"
        beamform(channel, *geometry_arrays, out=out, **case.kwargs)
    finally:
        del ballast
        cp.get_default_memory_pool().free_all_blocks()
    assert_close(ref, out)


def test_calls_on_two_streams_do_not_interfere():
    """Two calls queued on different streams, neither waited for, give what each gives alone."""
    cases = [make_case(n_frames=200, data=data, n_depth=24) for data in ("int12", "clutter")]
    inputs = [case.arrays(cp) for case in cases]
    refs = [beamform(*args, **case.kwargs) for case, args in zip(cases, inputs, strict=True)]
    cp.cuda.Stream.null.synchronize()
    streams = [cp.cuda.Stream(), cp.cuda.Stream()]
    outs = []
    for stream, case, args, ref in zip(streams, cases, inputs, refs, strict=True):
        with stream:
            outs.append(beamform(*args, out=cp.zeros_like(ref), wait=False, **case.kwargs))
    for stream in streams:
        stream.synchronize()
    for ref, out in zip(refs, outs, strict=True):
        assert_close(ref, out)


@pytest.mark.parametrize("n_frames", [1, 7, 16, 37, 64, 128, 200, 256])
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_any_ensemble_size(geometry: str, n_frames: int):
    """Beamforming the first frames alone gives the same as beamforming them among 400."""
    case = make_case(geometry, n_frames=400, n_depth=24)
    channel, *geometry_arrays = case.arrays(cp)
    ref = beamform(channel, *geometry_arrays, **case.kwargs)[:, :n_frames]
    got = beamform(cp.ascontiguousarray(channel[:, :, :n_frames]), *geometry_arrays, **case.kwargs)
    assert_close(ref, got)


@pytest.mark.parametrize("samples_per_step", [0.675, 3.0])
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_any_point_order(geometry: str, samples_per_step: float):
    """Shuffling the scan points shuffles the result and changes nothing else."""
    case = make_case(geometry, n_frames=40, samples_per_step=samples_per_step, n_depth=16)
    channel, rx, scan, arrivals = case.arrays(cp)
    ref = beamform(channel, rx, scan, arrivals, **case.kwargs)
    grid = np.arange(len(scan)).reshape(case.geometry.grid_shape)
    orders = {
        "depth_slow": np.moveaxis(grid, -1, 0).ravel(),
        "depth_middle": np.swapaxes(grid, -1, -2).ravel() if grid.ndim == 3 else grid.T.ravel(),
        "shuffled": np.random.default_rng(0).permutation(len(scan)),
    }
    for order in orders.values():
        order = cp.asarray(order)
        got = beamform(
            channel, rx, cp.ascontiguousarray(scan[order]), cp.ascontiguousarray(arrivals[order]), **case.kwargs
        )
        assert_close(ref[order], got)


@pytest.mark.parametrize("samples_per_step", [0.25, 0.675, 2.0, 4.0])
@pytest.mark.parametrize(
    ("data", "bar"), [("int12", BAR), ("float", FP16_BAR), ("clutter", FP16_BAR), ("int16", FP16_BAR)]
)
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_precisions_agree(geometry: str, data: str, bar: float, samples_per_step: float):
    case = make_case(geometry, data=data, samples_per_step=samples_per_step)
    args = case.arrays(cp)
    ref = beamform(*args, precision=Precision.FP32, **case.kwargs)
    got = beamform(*args, precision=Precision.FP16, **case.kwargs)
    assert_close(ref, got, bar)


def test_fp32_keeps_what_fp16_rounds_away():
    """On data that half precision cannot hold, the two precisions differ by its rounding error."""
    case = make_case(data="float")
    args = case.arrays(cp)
    fp32 = beamform(*args, precision=Precision.FP32, **case.kwargs)
    fp16 = beamform(*args, precision=Precision.FP16, **case.kwargs)
    assert 1e-6 < relative_rms(fp32, fp16) <= FP16_BAR


@pytest.mark.parametrize("data", ["tiny", "huge"])
def test_any_data_range(data: str):
    """Scaling the channel data scales the result."""
    case = make_case(data=data)
    channel, *geometry_arrays = case.arrays(cp)
    scale = cp.float32(2.0**-7 if data == "huge" else 2.0**90)
    ref = beamform(channel * scale, *geometry_arrays, **case.kwargs) / scale
    assert_close(ref, beamform(channel, *geometry_arrays, **case.kwargs))


# ---- Speed that must not depend on how the grid is stored ------------------------------------------

#: Large enough that a call takes milliseconds: (geometry, sizes).
TIMED_GRIDS = [
    ("matrix", {"n_depth": 128, "n_elements": (32, 32), "n_lines": (48, 32)}),
    ("linear", {"n_depth": 512, "n_lines": (257, 1)}),
    ("sector", {"n_depth": 128, "n_elements": (32, 32), "n_lines": (49, 33)}),
]


def fastest_call_s(case, repeats: int = 5) -> float:
    args = case.arrays(cp)
    out = cp.zeros((len(args[2]), case.channel_data.shape[2]), cp.complex64)
    times = []
    for _ in range(repeats + 1):  # the first call warms the memory pool
        cp.cuda.Stream.null.synchronize()
        start = time.perf_counter()
        beamform(*args, out=out, **case.kwargs)
        cp.cuda.Stream.null.synchronize()
        times.append(time.perf_counter() - start)
    return min(times[1:])


@pytest.mark.parametrize("point_order", ["depth_middle", "depth_slow"])
@pytest.mark.parametrize(("geometry", "sizes"), TIMED_GRIDS)
def test_a_grid_is_as_fast_in_any_axis_order(geometry: str, sizes: dict, point_order: str):
    """A scan grid stored with depth as a slower axis beamforms as fast as with depth fastest.

    The kernel shares work between neighbouring points, so it has to find the grid in the list of
    points whichever axis runs fastest. When it does not, the call is over ten times slower (as it
    is for points in no order at all), so a factor of 3 separates the two without timing noise.
    """
    options = {"n_frames": 128, "samples_per_step": 3.0, **sizes}
    reference_s = fastest_call_s(make_case(geometry, point_order="depth_fast", **options))
    assert fastest_call_s(make_case(geometry, point_order=point_order, **options)) < 3 * reference_s


# ---- Real RF data ----------------------------------------------------------------------------------


@pytest.mark.parametrize("n_frames", [1, 2, 7, 32, 33, 200])
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_rf_matches_iq_without_modulation(geometry: str, n_frames: int):
    """Real data give the real part of what the same data give as I/Q with a zero imaginary part.

    RF frames are beamformed two at a time, so this covers odd counts and frames not leaking into
    their neighbours.
    """
    case = make_case(geometry, n_frames=n_frames, n_depth=24)
    channel, *geometry_arrays = case.arrays(cp)
    kwargs = {**case.kwargs, "modulation_freq_hz": 0.0}
    rf = cp.ascontiguousarray(channel.real)
    ref = beamform(rf.astype(cp.complex64), *geometry_arrays, **kwargs)
    got = beamform(rf, *geometry_arrays, **kwargs)
    assert got.dtype == cp.float32
    assert got.shape == ref.shape
    assert_close(ref.real, got)
    assert float(cp.abs(ref.imag).max()) == 0


def test_rf_ignores_modulation_frequency():
    case = make_case(n_frames=8)
    channel, *geometry_arrays = case.arrays(cp)
    rf = cp.ascontiguousarray(channel.real)
    ref = beamform(rf, *geometry_arrays, **{**case.kwargs, "modulation_freq_hz": 0.0})
    got = beamform(rf, *geometry_arrays, **case.kwargs)
    assert bool(cp.array_equal(ref, got))


# ---- Behaviour around the kernel -------------------------------------------------------------------


def test_host_arrays_give_the_same_result():
    case = make_case(n_frames=16)
    ref = beamform(*case.arrays(cp), **case.kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the device-copy performance warning
        got = beamform(*case.arrays(np), **case.kwargs)
    assert isinstance(got, np.ndarray)
    assert_close(ref, cp.asarray(got))


@pytest.mark.parametrize("real", [False, True])
def test_accumulates_into_out(real: bool):
    case = make_case(n_frames=7)
    channel, *geometry_arrays = case.arrays(cp)
    if real:
        channel = cp.ascontiguousarray(channel.real)
    ref = beamform(channel, *geometry_arrays, **case.kwargs)
    out = cp.ones_like(ref)
    result = beamform(channel, *geometry_arrays, out=out, **case.kwargs)
    assert result is out
    assert_close(ref + 1, out)


def test_rejects_unsupported_inputs():
    case = make_case(n_frames=8)
    channel, rx, scan, arrivals = case.arrays(cp)
    with pytest.raises(TypeError, match="precision must be Precision"):
        beamform(channel, rx, scan, arrivals, precision="fp16", **case.kwargs)
    bad = channel.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(RuntimeError, match="NaN or infinity"):
        beamform(bad, rx, scan, arrivals, **case.kwargs)
