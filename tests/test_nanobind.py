"""Tests for beamforming with Array API-compatible backends."""

import subprocess
import sys
import textwrap
from typing import Any

import numpy as np
import pytest
from array_api_compat import is_cupy_namespace, is_jax_namespace, is_numpy_namespace

import mach
from mach._array_api import array_namespace
from mach.kernel import InterpolationType, beamform


def create_test_data(xp: Any) -> tuple[Any, Any, Any, Any, Any, int, int, int, int]:
    """Create test data using the specified array library."""
    # Sample dimensions
    n_receive_elements = 4
    n_samples = 100
    n_frames = 2
    n_scan_points = 8

    # Create RF data (shape: n_receive_elements, n_samples, n_frames)
    if is_numpy_namespace(xp) or is_cupy_namespace(xp):
        rf = xp.random.normal(size=(n_receive_elements, n_samples, n_frames)).astype(xp.float32)
        rf_complex = (
            rf + 1j * xp.random.normal(size=(n_receive_elements, n_samples, n_frames)).astype(xp.float32, copy=False)
        ).astype(xp.complex64, copy=False)
        coords = xp.random.normal(size=(n_receive_elements, 3)).astype(xp.float32)
        grid = xp.random.normal(size=(n_scan_points, 3)).astype(xp.float32)
        idt_matrix = xp.zeros(n_scan_points).astype(xp.float32)
    elif is_jax_namespace(xp):
        import jax

        rf = jax.random.normal(key=jax.random.PRNGKey(0), shape=(n_receive_elements, n_samples, n_frames)).astype(
            xp.float32
        )
        rf_complex = (
            rf
            + 1j
            * jax.random.normal(key=jax.random.PRNGKey(1), shape=(n_receive_elements, n_samples, n_frames)).astype(
                xp.float32, copy=False
            )
        ).astype(xp.complex64, copy=False)
        coords = jax.random.normal(key=jax.random.PRNGKey(2), shape=(n_receive_elements, 3)).astype(xp.float32)
        grid = jax.random.normal(key=jax.random.PRNGKey(3), shape=(n_scan_points, 3)).astype(xp.float32)
        idt_matrix = xp.zeros(n_scan_points).astype(xp.float32)
    else:
        raise ValueError(f"Unsupported array library: {xp}")

    return rf, rf_complex, coords, grid, idt_matrix, n_frames, n_receive_elements, n_samples, n_scan_points


@pytest.fixture
def test_data(xp):
    """Fixture providing test data for the given array backend."""
    return create_test_data(xp)


def test_beamform_with_real_data(xp, test_data):
    """Test beamforming with real data."""
    rf, _, coords, grid, idt_matrix, nframes, _, _, n_scan_points = test_data

    out = None
    if is_jax_namespace(xp):
        # JAX does not support in-place operations, so we need to create a writable output array
        import cupy as cp

        out = cp.zeros((n_scan_points, nframes), dtype=rf.dtype)

    # Test with real data
    output_real = beamform(
        channel_data=rf,
        rx_coords_m=coords,
        scan_coords_m=grid,
        tx_wave_arrivals_s=idt_matrix,
        out=out,
        f_number=2.0,
        rx_start_s=0.0,
        sampling_freq_hz=1e6,
        sound_speed_m_s=1500.0,
    )

    # Verify output shape and type
    assert output_real.shape == (n_scan_points, nframes)

    # If beamform created output_real, it should have the same type/namespace as input
    if out is None:
        assert array_namespace(output_real) == array_namespace(rf)


STREAM_TEST_KWARGS = {
    "f_number": 2.0,
    "rx_start_s": 0.0,
    "sampling_freq_hz": 1e6,
    "sound_speed_m_s": 1500.0,
    "modulation_freq_hz": 0.0,
}


def make_stream_test_data(cp, dtype):
    """Return channel data and geometry whose beamformed output is nonzero."""
    rf, iq, coords, grid, arrivals, *_ = create_test_data(cp)
    channel_data = (iq if dtype == cp.complex64 else rf).astype(dtype)
    coords.fill(0)
    grid.fill(0)
    grid[:, 2] = 0.02
    return channel_data, coords, grid, arrivals


def hold_stream(cp, stream, seconds=0.5):
    """Queue a GPU busy-wait so later work on ``stream`` starts after ``seconds``."""
    spin = cp.RawKernel(
        r"""
        extern "C" __global__ void spin(unsigned long long duration_ns) {
            unsigned long long start, now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
            do {
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            } while (now - start < duration_ns);
        }
        """,
        "spin",
    )
    with stream:
        spin((1,), (1,), (cp.uint64(int(seconds * 1e9)),))


def test_beamform_rejects_invalid_stream():
    rf, _, coords, grid, arrivals, *_ = create_test_data(np)
    with pytest.raises(TypeError, match="stream"):
        beamform(rf, coords, grid, arrivals, stream="not a stream", **STREAM_TEST_KWARGS)


def test_beamform_rejects_array_on_another_device():
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("requires two CUDA devices")
    with cp.cuda.Device(1):
        rf, _, _, _, _, *_ = create_test_data(cp)
        cp.cuda.Device().synchronize()
    with cp.cuda.Device(0):
        _, _, coords, grid, arrivals, n_frames, _, _, n_points = create_test_data(cp)
        out = cp.zeros((n_points, n_frames), dtype=cp.float32)
        with pytest.raises(ValueError, match="current CUDA device"):
            beamform(rf, coords, grid, arrivals, out=out, **STREAM_TEST_KWARGS)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("initial_output", [None, 0, 3])
def test_beamform_output_is_ordered_on_stream(complex_input, initial_output):
    """Work queued after beamform on the same stream sees its output."""
    cp = pytest.importorskip("cupy")
    with cp.cuda.Stream.null:
        channel_data, coords, grid, arrivals = make_stream_test_data(cp, cp.complex64 if complex_input else cp.float32)
        expected = beamform(channel_data, coords, grid, arrivals, **STREAM_TEST_KWARGS)
        cp.cuda.Stream.null.synchronize()
        assert bool(cp.any(expected != 0))
        out = None
        if initial_output is not None:
            out = cp.full(expected.shape, initial_output, dtype=channel_data.dtype)

        result = beamform(channel_data, coords, grid, arrivals, out=out, **STREAM_TEST_KWARGS)
        # Queue the consumer on the launch stream before waiting for completion.
        power = cp.sum(cp.abs(result) ** 2, axis=-1)
        cp.cuda.Stream.null.synchronize()
        expected = expected + (initial_output or 0)
        cp.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
        cp.testing.assert_allclose(power, cp.sum(cp.abs(expected) ** 2, axis=-1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("stream_arg", ["current", "object", "int"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_beamform_waits_for_work_on_side_stream(stream_arg, dtype):
    """beamform must run on the requested non-blocking stream, after earlier work on it.

    The input is written on a busy non-blocking stream. If Mach launched on the
    default stream instead, it would read the input before the write (all zeros).
    float64 input also checks that the dtype conversion runs on the same stream.
    """
    cp = pytest.importorskip("cupy")
    source, coords, grid, arrivals = make_stream_test_data(cp, getattr(cp, dtype))
    expected = beamform(source, coords, grid, arrivals, **STREAM_TEST_KWARGS)
    cp.cuda.Device().synchronize()
    assert bool(cp.any(expected != 0))

    side = cp.cuda.Stream(non_blocking=True)
    channel_data = cp.zeros_like(source)
    out = cp.zeros_like(expected)
    cp.cuda.Device().synchronize()

    with side:
        hold_stream(cp, side)
        channel_data[...] = source
    if stream_arg == "current":
        with side:
            beamform(channel_data, coords, grid, arrivals, out=out, **STREAM_TEST_KWARGS)
    else:
        stream = side if stream_arg == "object" else side.ptr
        beamform(channel_data, coords, grid, arrivals, out=out, stream=stream, **STREAM_TEST_KWARGS)

    # beamform returned while the stream was still busy, so it did not block.
    assert not side.done
    side.synchronize()
    cp.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_beamform_with_cpu_arrays_waits_for_stream():
    """With any CPU array, beamform finishes the stream's work before returning."""
    cp = pytest.importorskip("cupy")
    source, coords, grid, arrivals = make_stream_test_data(cp, cp.float32)
    expected = beamform(source, coords, grid, arrivals, **STREAM_TEST_KWARGS)
    cp.cuda.Device().synchronize()

    side = cp.cuda.Stream(non_blocking=True)
    channel_data = cp.zeros_like(source)
    out = np.zeros(expected.shape, dtype=np.float32)
    cp.cuda.Device().synchronize()
    with side:
        hold_stream(cp, side)
        channel_data[...] = source
    beamform(channel_data, coords.get(), grid.get(), arrivals.get(), out=out, stream=side, **STREAM_TEST_KWARGS)

    assert side.done
    np.testing.assert_allclose(out, expected.get(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("use_context", [False, True])
def test_beamform_on_torch_side_stream(use_context):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA PyTorch")
    cp = pytest.importorskip("cupy")
    source, coords, grid, arrivals = (torch.from_dlpack(array) for array in make_stream_test_data(cp, cp.float32))
    expected = beamform(source, coords, grid, arrivals, **STREAM_TEST_KWARGS)
    torch.cuda.synchronize()
    assert bool(torch.any(expected != 0))

    side = torch.cuda.Stream()
    channel_data = torch.zeros_like(source)
    out = torch.zeros_like(expected)
    torch.cuda.synchronize()
    with torch.cuda.stream(side):
        hold_stream(cp, cp.cuda.ExternalStream(side.cuda_stream))
        channel_data.copy_(source)
        if use_context:
            beamform(channel_data, coords, grid, arrivals, out=out, **STREAM_TEST_KWARGS)
    if not use_context:
        beamform(channel_data, coords, grid, arrivals, out=out, stream=side, **STREAM_TEST_KWARGS)

    assert not side.query()
    side.synchronize()
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_beamform_with_complex_data(xp, test_data):
    """Test beamforming with complex data."""
    _, rf_complex, coords, grid, idt_matrix, nframes, _, _, n_scan_points = test_data

    out = None
    if is_jax_namespace(xp):
        # JAX does not support in-place operations, so we need to create a writable output array
        import cupy as cp

        out = cp.zeros((n_scan_points, nframes), dtype=rf_complex.dtype)

    # Test with complex data
    output_complex = beamform(
        channel_data=rf_complex,
        rx_coords_m=coords,
        scan_coords_m=grid,
        tx_wave_arrivals_s=idt_matrix,
        out=out,
        f_number=2.0,
        rx_start_s=0.0,
        sampling_freq_hz=1e6,
        sound_speed_m_s=1500.0,
        modulation_freq_hz=5e6,
    )

    # Verify output shape and type
    assert output_complex.shape == (n_scan_points, nframes)

    # If beamform created output_complex, it should have the same type/namespace as input
    if out is None:
        assert array_namespace(output_complex) == array_namespace(rf_complex)


@pytest.mark.parametrize(
    "tukey_alpha",
    [0.0, 0.5, 1.0],
)
def test_beamform_apodization(xp, test_data, tukey_alpha):
    """Test beamforming with and without apodization."""
    _, rf_complex, coords, grid, idt_matrix, nframes, _, _, n_scan_points = test_data

    out = None
    if is_jax_namespace(xp):
        # JAX does not support in-place operations, so we need to create a writable output array
        import cupy as cp

        out = cp.zeros((n_scan_points, nframes), dtype=rf_complex.dtype)

    # Test with and without apodization
    output = beamform(
        channel_data=rf_complex,
        rx_coords_m=coords,
        scan_coords_m=grid,
        tx_wave_arrivals_s=idt_matrix,
        out=out,
        f_number=2.0,
        rx_start_s=0.0,
        sampling_freq_hz=1e6,
        sound_speed_m_s=1500.0,
        modulation_freq_hz=5e6,
        tukey_alpha=tukey_alpha,
    )

    # Verify output shape
    assert output.shape == (n_scan_points, nframes)

    # If beamform created output, it should have the same type/namespace as input
    if out is None:
        assert array_namespace(output) == array_namespace(rf_complex)


def test_beamform_mixed_cpu_gpu_arrays(xp, test_data):
    """Test beamforming with inputs on both CPU."""
    if is_numpy_namespace(xp):
        pytest.skip("Numpy is only on CPU, so this test is not relevant")

    _, rf_complex, coords, grid, idt_matrix, nframes, _, _, n_scan_points = test_data

    out = None
    if is_jax_namespace(xp):
        # JAX does not support in-place operations, so we need to create a writable output array
        import cupy as cp

        out = cp.zeros((n_scan_points, nframes), dtype=rf_complex.dtype)

    # Data should already be on the GPU
    # Try moving one of the inputs to the CPU to check that it works
    # just with a warning
    if is_cupy_namespace(xp):
        import cupy as cp

        grid = cp.asnumpy(grid)
    else:
        grid = np.array(grid)

    with pytest.warns(UserWarning, match=".*latency.*"):
        output = beamform(
            channel_data=rf_complex,
            rx_coords_m=coords,
            scan_coords_m=grid,
            tx_wave_arrivals_s=idt_matrix,
            out=out,
            f_number=2.0,
            rx_start_s=0.0,
            sampling_freq_hz=1e6,
            sound_speed_m_s=1500.0,
            modulation_freq_hz=5e6,
        )

    # Verify output shape
    assert output.shape == (n_scan_points, nframes)

    # If beamform created output, it should have the same type/namespace as input
    if out is None:
        assert array_namespace(output) == array_namespace(rf_complex)


@pytest.mark.parametrize(
    "f_number",
    [1.0, 3.0],
)
@pytest.mark.parametrize(
    "alpha",
    [0.0, 1.0],
)
@pytest.mark.parametrize(
    "interp_type",
    [InterpolationType.Linear, InterpolationType.NearestNeighbor, InterpolationType.Quadratic],
)
def test_beamform_parameters(xp, test_data, f_number, alpha, interp_type):
    """Test beamforming with different parameter values."""
    _, rf_complex, coords, grid, idt_matrix, nframes, _, _, n_scan_points = test_data

    out = None
    if is_jax_namespace(xp):
        # JAX does not support in-place operations, so we need to create a writable output array
        import cupy as cp

        out = cp.zeros((n_scan_points, nframes), dtype=rf_complex.dtype)

    # Test with different parameters
    output = beamform(
        channel_data=rf_complex,
        rx_coords_m=coords,
        scan_coords_m=grid,
        tx_wave_arrivals_s=idt_matrix,
        out=out,
        f_number=f_number,
        rx_start_s=0.0,
        sampling_freq_hz=1e6,
        sound_speed_m_s=1500.0,
        modulation_freq_hz=5e6,
        tukey_alpha=alpha,
        interp_type=interp_type,
    )

    # Verify output shape
    assert output.shape == (n_scan_points, nframes)

    # If beamform created output, it should have the same type/namespace as input
    if out is None:
        assert array_namespace(output) == array_namespace(rf_complex)


def test_data_shape_errors(xp, test_data):
    """Test that the beamform function raises an error if the data shapes are not correct."""
    _, rf_complex, coords, grid, idt_matrix, nframes, _, _, n_scan_points = test_data

    out = None
    if is_jax_namespace(xp):
        # JAX does not support in-place operations, so we need to create a writable output array
        import cupy as cp

        out = cp.zeros((n_scan_points, nframes), dtype=rf_complex.dtype)

    # Test with different parameters
    num_rx_elements = rf_complex.shape[0]
    with pytest.raises(RuntimeError, match="Dimension mismatch in receive elements"):
        _ = beamform(
            channel_data=rf_complex[: num_rx_elements // 2],
            rx_coords_m=coords,
            scan_coords_m=grid,
            tx_wave_arrivals_s=idt_matrix,
            out=out,
            f_number=2.0,
            rx_start_s=0.0,
            sampling_freq_hz=1e6,
            sound_speed_m_s=1500.0,
            modulation_freq_hz=5e6,
        )

    # Test with boolean data
    with pytest.raises(TypeError, match="channel_data must be array with dtype=numeric"):
        _ = beamform(
            channel_data=rf_complex.astype(bool),
            rx_coords_m=coords,
            scan_coords_m=grid,
            tx_wave_arrivals_s=idt_matrix,
            out=out,
            f_number=2.0,
            rx_start_s=0.0,
            sampling_freq_hz=1e6,
            sound_speed_m_s=1500.0,
            modulation_freq_hz=5e6,
        )


def test_beamform_numpy_inputs_in_fresh_process():
    """beamform works when it makes the process's first CUDA call.

    With NumPy-only inputs, beamform allocates device buffers before anything has created a CUDA
    context. This must run in a fresh interpreter: earlier tests (and CuPy) already create one.
    """
    code = textwrap.dedent(
        """
        import numpy as np
        from mach.kernel import beamform

        rng = np.random.default_rng(0)
        out = beamform(
            channel_data=rng.normal(size=(4, 100, 2)).astype(np.float32),
            rx_coords_m=rng.normal(size=(4, 3)).astype(np.float32),
            scan_coords_m=rng.normal(size=(8, 3)).astype(np.float32),
            tx_wave_arrivals_s=np.zeros(8, dtype=np.float32),
            f_number=2.0,
            rx_start_s=0.0,
            sampling_freq_hz=1e6,
            sound_speed_m_s=1500.0,
        )
        assert out.shape == (8, 2), out.shape
        """
    )
    # S603 is a documented false positive (ruff#4045): the arguments are this interpreter and a constant script
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)  # noqa: S603
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_nvcc_version():
    """Test that the NVCC version is correctly exposed."""
    assert hasattr(mach.kernel, "__nvcc_version__")
    assert mach.kernel.__nvcc_version__ is not None
    # version-style: X.Y.Z
    major_version_str, minor_version_str, _ = mach.kernel.__nvcc_version__.split(".")
    major_version = int(major_version_str)
    minor_version = int(minor_version_str)
    assert major_version >= 12, f"NVCC version {major_version} is less than required minimum 11"
    assert minor_version >= 0, f"NVCC version {minor_version} is less than required minimum 0"
