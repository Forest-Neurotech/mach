"""Tests for beamforming with Array API-compatible backends."""

import subprocess
import sys
import textwrap
import threading
import time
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


def test_beamform_releases_gil():
    """beamform releases the GIL during its CUDA work, so other Python threads keep running.

    A ticker thread records the longest gap between its loop iterations. If beamform held the GIL
    for the whole host<->device copy, kernel and synchronize, that gap would be about as long as
    the call itself; with the GIL released it stays far shorter.
    """
    rng = np.random.default_rng(0)
    n_receive_elements, n_samples, n_frames, n_scan_points = 512, 2048, 32, 400_000
    channel_data = rng.normal(size=(n_receive_elements, n_samples, n_frames)).astype(np.float32)
    rx_coords_m = np.zeros((n_receive_elements, 3), dtype=np.float32)
    rx_coords_m[:, 0] = np.linspace(-20e-3, 20e-3, n_receive_elements)
    scan_coords_m = np.zeros((n_scan_points, 3), dtype=np.float32)
    scan_coords_m[:, 0] = rng.uniform(-20e-3, 20e-3, n_scan_points)
    scan_coords_m[:, 2] = rng.uniform(5e-3, 40e-3, n_scan_points)
    tx_wave_arrivals_s = (scan_coords_m[:, 2] / 1540.0).astype(np.float32)
    out = np.empty((n_scan_points, n_frames), dtype=np.float32)

    def run_beamform() -> float:
        start = time.perf_counter()
        beamform(
            channel_data=channel_data,
            rx_coords_m=rx_coords_m,
            scan_coords_m=scan_coords_m,
            tx_wave_arrivals_s=tx_wave_arrivals_s,
            out=out,
            f_number=0.5,
            rx_start_s=0.0,
            sampling_freq_hz=20e6,
            sound_speed_m_s=1540.0,
            tukey_alpha=0.0,
            interp_type=InterpolationType.Quadratic,
        )
        return time.perf_counter() - start

    run_beamform()  # warm up: CUDA context, module load and memory pool

    started = threading.Event()
    stop = threading.Event()
    max_gap_s = 0.0

    def ticker() -> None:
        nonlocal max_gap_s
        previous = time.perf_counter()
        started.set()
        while not stop.is_set():
            now = time.perf_counter()
            max_gap_s = max(max_gap_s, now - previous)
            previous = now

    thread = threading.Thread(target=ticker)
    thread.start()
    try:
        started.wait()
        duration_s = run_beamform()
    finally:
        stop.set()
        thread.join()

    assert duration_s > 0.01, f"beamform took {duration_s * 1e3:.1f} ms: too short to tell whether it held the GIL"
    assert max_gap_s < 0.5 * duration_s, (
        f"ticker thread stalled for {max_gap_s * 1e3:.1f} ms during a {duration_s * 1e3:.1f} ms beamform call: "
        "the GIL was not released"
    )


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
