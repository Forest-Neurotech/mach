"""Small synthetic acquisitions for testing and benchmarking the tensor-core kernel.

Three probe and scan-grid types, shaped like real acquisitions (I/Q sampled at 2.5 MHz, demodulated at
3.5 MHz) but small enough to beamform in milliseconds:

- ``matrix``: matrix array, plane wave, Cartesian (azimuth, elevation, depth) grid
- ``linear``: linear array, plane wave steered by 5 degrees, (lateral, depth) image
- ``sector``: matrix array, diverging wave from a virtual source behind the probe, polar
  (azimuth, elevation, range) grid

Used by ``tests/test_tensor_core.py``, ``tools/tensor_core/tc_validate.py`` and
``tools/tensor_core/tc_bench.py``.
"""

from dataclasses import dataclass, field

import numpy as np

SOUND_SPEED_M_S = 1540.0
SAMPLING_FREQ_HZ = 2.5e6
MODULATION_FREQ_HZ = 3.5e6
RX_START_S = 3e-6
MATRIX_PITCH_M = 0.208e-3
LINEAR_PITCH_M = 0.3e-3
FIRST_DEPTH_M = 4e-3
STEERING_ANGLE_RAD = np.deg2rad(5.0)
VIRTUAL_SOURCE_M = np.array([0.0, 0.0, -3e-3])

GEOMETRIES = ("matrix", "linear", "sector")
#: How the scan points are ordered in memory: which grid axis is contiguous.
POINT_ORDERS = ("depth_fast", "depth_middle", "depth_slow", "shuffled")
IQ_KINDS = ("int12", "int13", "int16", "float", "tiny", "huge", "clutter")

#: Default (elements, scan lines) per geometry: (n_x, n_y) each.
DEFAULT_SIZES = {
    "matrix": {"n_elements": (24, 8), "n_lines": (10, 4)},
    "linear": {"n_elements": (128, 1), "n_lines": (33, 1)},
    "sector": {"n_elements": (16, 16), "n_lines": (9, 5)},
}


@dataclass
class Geometry:
    """Probe, scan points and transmit arrivals, as ``mach.kernel.beamform`` takes them."""

    rx_coords_m: np.ndarray  # (n_rx, 3) float32
    scan_coords_m: np.ndarray  # (n_scan, 3) float32
    tx_arrivals_s: np.ndarray  # (n_scan,) float32
    grid_shape: tuple[int, ...]  # shape of the scan grid in memory order (the last axis is contiguous)


def _centered(n: int, pitch: float) -> np.ndarray:
    return (np.arange(n) - (n - 1) / 2) * pitch


def make_geometry(
    kind: str = "matrix",
    *,
    samples_per_step: float = 0.675,
    n_depth: int = 40,
    n_elements: tuple[int, int] | None = None,
    n_lines: tuple[int, int] | None = None,
    point_order: str = "depth_fast",
    seed: int = 0,
) -> Geometry:
    """Build one of the synthetic geometries.

    Args:
        kind: One of ``GEOMETRIES``.
        samples_per_step: On-axis round-trip delay between neighbouring points in depth (or range), in
            samples. The depth step is ``samples_per_step * c / (2 * fs)``, so this is the ratio of the
            sampling rate to the grid spacing: 0.25 is four points per sample, 4 is four samples per point.
        n_depth: Points in depth (or range).
        n_elements: Receive elements in (x, y); default from ``DEFAULT_SIZES``.
        n_lines: Scan lines in (azimuth, elevation); default from ``DEFAULT_SIZES``.
        point_order: One of ``POINT_ORDERS``.
        seed: For ``point_order="shuffled"``.
    """
    if kind not in GEOMETRIES:
        raise ValueError(f"kind must be one of {GEOMETRIES}, got {kind!r}")
    n_elements = n_elements or DEFAULT_SIZES[kind]["n_elements"]
    n_lines = n_lines or DEFAULT_SIZES[kind]["n_lines"]
    element_pitch = LINEAR_PITCH_M if kind == "linear" else MATRIX_PITCH_M

    rx_x, rx_y = np.meshgrid(
        _centered(n_elements[0], element_pitch), _centered(n_elements[1], element_pitch), indexing="xy"
    )
    rx_coords = np.stack([rx_x, rx_y, np.zeros_like(rx_x)], axis=-1).reshape(-1, 3)

    depth = FIRST_DEPTH_M + np.arange(n_depth) * samples_per_step * SOUND_SPEED_M_S / (2 * SAMPLING_FREQ_HZ)
    if kind == "sector":
        azimuth = np.deg2rad(np.linspace(-30, 30, n_lines[0]))
        elevation = np.deg2rad(np.linspace(-20, 20, n_lines[1]))
        az, el, r = np.meshgrid(azimuth, elevation, depth, indexing="ij")
        grid = np.stack([r * np.sin(az) * np.cos(el), r * np.sin(el), r * np.cos(az) * np.cos(el)], axis=-1)
    else:
        line_pitch = (MATRIX_PITCH_M, MATRIX_PITCH_M / 2) if kind == "matrix" else (LINEAR_PITCH_M, 0.0)
        grid = np.stack(
            np.meshgrid(
                _centered(n_lines[0], line_pitch[0]), _centered(n_lines[1], line_pitch[1]), depth, indexing="ij"
            ),
            axis=-1,
        )

    # grid is (azimuth, elevation, depth, 3); reorder the first three axes for the requested memory order
    axis_order = {"depth_fast": (0, 1, 2), "shuffled": (0, 1, 2), "depth_middle": (0, 2, 1), "depth_slow": (2, 0, 1)}
    if point_order not in axis_order:
        raise ValueError(f"point_order must be one of {POINT_ORDERS}, got {point_order!r}")
    grid = grid.transpose(*axis_order[point_order], 3)
    grid_shape = tuple(n for n in grid.shape[:3] if n > 1)
    scan_coords = grid.reshape(-1, 3)
    if point_order == "shuffled":
        scan_coords = scan_coords[np.random.default_rng(seed).permutation(len(scan_coords))]
        grid_shape = (len(scan_coords),)

    if kind == "matrix":
        tx_arrivals = scan_coords[:, 2] / SOUND_SPEED_M_S
    elif kind == "linear":
        direction = np.array([np.sin(STEERING_ANGLE_RAD), 0.0, np.cos(STEERING_ANGLE_RAD)])
        tx_arrivals = scan_coords @ direction / SOUND_SPEED_M_S + 2e-6
    else:
        source_distance = np.linalg.norm(VIRTUAL_SOURCE_M)
        tx_arrivals = (np.linalg.norm(scan_coords - VIRTUAL_SOURCE_M, axis=1) - source_distance) / SOUND_SPEED_M_S

    return Geometry(
        rx_coords_m=np.ascontiguousarray(rx_coords, dtype=np.float32),
        scan_coords_m=np.ascontiguousarray(scan_coords, dtype=np.float32),
        tx_arrivals_s=np.ascontiguousarray(tx_arrivals, dtype=np.float32),
        grid_shape=grid_shape,
    )


def make_iq(kind: str, shape: tuple[int, int, int], seed: int = 0) -> np.ndarray:
    """Random complex64 channel data of ``shape`` (n_rx, n_samples, n_frames).

    - ``int12`` / ``int13`` / ``int16``: integers of that many bits. Half precision holds 12 exactly.
    - ``float``: unit Gaussian. ``tiny`` / ``huge``: Gaussian at 1e-12 / 1e12.
    - ``clutter``: a strong static part plus a part 60 dB down that changes from frame to frame.
    """
    rng = np.random.default_rng(seed)
    parts_shape = (*shape, 2)
    if kind in ("int12", "int13", "int16"):
        peak = 2 ** (int(kind[3:]) - 1) - 1
        iq = rng.integers(-peak, peak + 1, size=parts_shape).astype(np.float32)
    elif kind in ("float", "tiny", "huge"):
        scale = {"float": 1.0, "tiny": 1e-12, "huge": 1e12}[kind]
        iq = (scale * rng.standard_normal(parts_shape)).astype(np.float32)
    elif kind == "clutter":
        static = 1000 * rng.standard_normal((shape[0], shape[1], 1, 2))
        iq = (static + rng.standard_normal(parts_shape)).astype(np.float32)
    else:
        raise ValueError(f"kind must be one of {IQ_KINDS}, got {kind!r}")
    return (iq[..., 0] + 1j * iq[..., 1]).astype(np.complex64)


@dataclass
class SyntheticCase:
    """Inputs of one ``beamform`` call."""

    channel_data: np.ndarray  # (n_rx, n_samples, n_frames) complex64
    geometry: Geometry
    kwargs: dict = field(default_factory=dict)  # the keyword arguments of beamform

    def arrays(self, xp=np):
        """The positional arguments of ``beamform`` as arrays of namespace ``xp`` (numpy or cupy)."""
        g = self.geometry
        return tuple(xp.asarray(a) for a in (self.channel_data, g.rx_coords_m, g.scan_coords_m, g.tx_arrivals_s))


def make_case(
    kind: str = "matrix",
    *,
    n_frames: int = 32,
    data: str = "int12",
    n_samples: int | None = None,
    f_number: float = 1.0,
    tukey_alpha: float = 0.5,
    **geometry_options,
) -> SyntheticCase:
    """A synthetic acquisition and its beamforming parameters.

    Args:
        kind: One of ``GEOMETRIES``.
        n_frames: Ensemble size.
        data: One of ``IQ_KINDS``.
        n_samples: Record length. Default: enough to cover the deepest point's round trip. When given,
            the record is centred on the middle scan point's round trip (for testing very short records).
        f_number, tukey_alpha: As for ``beamform``.
        **geometry_options: Passed to ``make_geometry``.
    """
    geometry = make_geometry(kind, **geometry_options)
    scan, tx = geometry.scan_coords_m, geometry.tx_arrivals_s
    rx_start_s = RX_START_S
    if n_samples is None:
        # generous upper bound on any receive path: the farthest point's range plus the probe's half-width
        latest_s = float(tx.max()) + float(np.linalg.norm(scan, axis=1).max() + 4e-3) / SOUND_SPEED_M_S
        n_samples = int(np.ceil((latest_s - rx_start_s) * SAMPLING_FREQ_HZ)) + 4
    else:
        middle = len(scan) // 2
        round_trip_s = float(tx[middle]) + float(scan[middle, 2]) / SOUND_SPEED_M_S
        rx_start_s = round_trip_s - 0.5 * (n_samples - 1) / SAMPLING_FREQ_HZ
    kwargs = {
        "f_number": f_number,
        "rx_start_s": rx_start_s,
        "sampling_freq_hz": SAMPLING_FREQ_HZ,
        "sound_speed_m_s": SOUND_SPEED_M_S,
        "modulation_freq_hz": MODULATION_FREQ_HZ,
        "tukey_alpha": tukey_alpha,
    }
    channel_data = make_iq(data, (len(geometry.rx_coords_m), n_samples, n_frames))
    return SyntheticCase(channel_data=channel_data, geometry=geometry, kwargs=kwargs)


# ---- Cases for validating one build against another ------------------------------------------------

ENSEMBLE_SIZES = (1, 7, 16, 32, 37, 64, 128, 200, 256, 400)
SAMPLES_PER_STEP = (0.17, 0.25, 0.5, 0.675, 1.0, 1.5, 2.0, 2.7, 3.0, 4.0)


@dataclass(frozen=True)
class ValidationCase:
    """One ``beamform`` call whose output is compared between two builds of mach."""

    name: str
    case_options: dict  # the arguments of make_case
    nearest: bool = False  # nearest-neighbour instead of linear interpolation
    real: bool = False  # RF: beamform the real part of the channel data, without modulation

    @property
    def exact_in_fp16(self) -> bool:
        """Whether half precision holds the channel data exactly, so that "fp16" loses nothing."""
        return self.case_options.get("data", "int12") == "int12"

    def build(self) -> SyntheticCase:
        case = make_case(**self.case_options)
        if self.real:
            case.channel_data = np.ascontiguousarray(case.channel_data.real)
            case.kwargs["modulation_freq_hz"] = 0.0
        return case


def validation_cases() -> list[ValidationCase]:  # noqa: C901
    """Everything the kernel must not depend on: ensemble size, sampling rate, point order, data range, ..."""
    cases = []

    def add(name: str, *, nearest: bool = False, real: bool = False, **case_options):
        cases.append(ValidationCase(name, case_options, nearest=nearest, real=real))

    for kind in GEOMETRIES:
        for n_frames in ENSEMBLE_SIZES:
            add(f"ensemble/{kind}/{n_frames}", kind=kind, n_frames=n_frames, n_depth=24)
        for samples_per_step in SAMPLES_PER_STEP:
            add(f"sampling/{kind}/{samples_per_step}", kind=kind, samples_per_step=samples_per_step)
        for samples_per_step in (0.675, 3.0):
            for point_order in ("depth_middle", "depth_slow", "shuffled"):
                add(
                    f"order/{kind}/{samples_per_step}/{point_order}",
                    kind=kind,
                    n_frames=40,
                    n_depth=16,
                    samples_per_step=samples_per_step,
                    point_order=point_order,
                )
        for data in IQ_KINDS:
            add(f"data/{kind}/{data}", kind=kind, data=data)
        for nearest in (False, True):
            for tukey_alpha in (0.0, 0.5, 1.0):
                name = f"interp/{kind}/{'nearest' if nearest else 'linear'}/{tukey_alpha}"
                add(name, nearest=nearest, kind=kind, n_frames=24, tukey_alpha=tukey_alpha)
        # RF: odd and even frame counts (two frames are beamformed as one complex frame), slow and fast delay steps
        for n_frames in (1, 2, 7, 32, 33, 200):
            for samples_per_step in (0.675, 2.7):
                add(
                    f"rf/{kind}/{n_frames}/{samples_per_step}",
                    real=True,
                    kind=kind,
                    n_frames=n_frames,
                    n_depth=24,
                    samples_per_step=samples_per_step,
                )
        add(f"rf/{kind}/float", real=True, kind=kind, data="float")
        add(f"rf/{kind}/nearest", real=True, nearest=True, kind=kind, n_frames=24)
    for f_number in (0.5, 2.0, 4.0):
        add(f"f_number/{f_number}", n_frames=16, f_number=f_number)
    for n_samples in (1, 2, 5, 8, 9):  # records shorter than one 8-sample window
        add(f"short/{n_samples}", n_frames=16, n_samples=n_samples, samples_per_step=0.05, n_depth=16, f_number=0.3)
    return cases
