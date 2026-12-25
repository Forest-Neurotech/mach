"""Speed of mach's kernel on one GPU, at both precisions (Precision.FP16, the default, and Precision.FP32).

    python tc_bench.py --fixture fixture.npz --out bench.json [--parts frames,sweep,data,rf,synth,mem]

The fixture is a real acquisition as ``bridge.process.mach_tc_bench fixture`` writes it. Results are
written to ``--out`` after every row, and an existing file's parts are kept, so a run can be resumed.

Parts:
    frames   every common ensemble size
    sweep    the grid's depth step from 1/4 to 6 times its own (sampling rate against grid spacing)
    data     integer I/Q (exact in half precision) against non-integer I/Q
    rf       the fixture's real part as RF data
    synth    the synthetic linear-array and sector geometries of tests/tensor_cases.py, at a realistic size
    mem      device memory used by a call

Every row times both precisions and reports how far "fp16" is from "fp32" (iq_rel_rms). To compare
with another commit, run the tool in an environment built from it; tc_validate.py compares outputs.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import cupy as cp
import numpy as np

from mach.kernel import Precision, beamform

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from tensor_cases import make_case

ENSEMBLE_SIZES = [16, 32, 64, 128, 200, 256, 400]
DEPTH_STEP_RATIOS = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
NON_INTEGER_FACTOR = 0.7310586  # scales integer I/Q to values half precision cannot hold exactly
TIMING_BUDGET_S = 40.0  # per timing: stop repeating once this much has been spent
BEAMFORM_KWARGS = ("sampling_freq_hz", "modulation_freq_hz", "sound_speed_m_s", "f_number", "rx_start_s", "tukey_alpha")


def time_call(fn, iters: int, warmup: int = 1):
    """Median, 10th and 90th percentile time of ``fn`` in ms (GPU events), the repeat count, and its last result."""
    for _ in range(warmup):
        out = fn()
    cp.cuda.Stream.null.synchronize()
    times_ms, t_start = [], time.monotonic()
    for i in range(iters):
        start, end = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        times_ms.append(cp.cuda.get_elapsed_time(start, end))
        if i >= 1 and time.monotonic() - t_start > TIMING_BUDGET_S:
            break
    return (
        float(np.median(times_ms)),
        float(np.percentile(times_ms, 10)),
        float(np.percentile(times_ms, 90)),
        len(times_ms),
        out,
    )


def free_device_memory() -> None:
    cp.get_default_memory_pool().free_all_blocks()


def time_precisions(channel, rx, scan, tx, kwargs, iters: int, fp32_iters: int, keep_outputs: bool = False):
    """Time both precisions on the same inputs, and compare their outputs."""
    n_frames = channel.shape[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fp32_ms, fp32_p10, fp32_p90, fp32_n, ref = time_call(
            lambda: beamform(channel, rx, scan, tx, precision=Precision.FP32, **kwargs), fp32_iters
        )
        fp16_ms, fp16_p10, fp16_p90, fp16_n, got = time_call(
            lambda: beamform(channel, rx, scan, tx, precision=Precision.FP16, **kwargs), iters
        )
    row = {
        "n_frames": int(n_frames),
        "n_vox": int(scan.shape[0]),
        "n_rx": int(rx.shape[0]),
        "n_s": int(channel.shape[1]),
        "fp16_ms_per_image": fp16_ms / n_frames,
        "fp32_ms_per_image": fp32_ms / n_frames,
        "fp16_ms_p10": fp16_p10 / n_frames,
        "fp16_ms_p90": fp16_p90 / n_frames,
        "fp32_ms_p10": fp32_p10 / n_frames,
        "fp32_ms_p90": fp32_p90 / n_frames,
        "fp16_iters": fp16_n,
        "fp32_iters": fp32_n,
        "iq_rel_rms": float(cp.linalg.norm(got - ref) / cp.linalg.norm(ref)),
        "finite": bool(cp.isfinite(got).all()),
    }
    if keep_outputs:
        return row, ref, got
    del ref, got
    free_device_memory()
    return row


def with_n_frames(channel: np.ndarray, n_frames: int) -> np.ndarray:
    """The first ``n_frames`` frames, repeating the acquisition if it has fewer."""
    available = channel.shape[-1]
    if n_frames > available:
        channel = np.concatenate([channel, channel[..., : n_frames - available]], axis=-1)
    return np.ascontiguousarray(channel[..., :n_frames])


def resample_depth(scan: np.ndarray, tx: np.ndarray, shape, ratio: float):
    """The fixture's grid with its depth step multiplied by ``ratio``, over the same depth range."""
    nx, ny, nz = shape
    scan_grid, tx_grid = scan.reshape(nx, ny, nz, 3), tx.reshape(nx, ny, nz)
    position = np.arange(0, nz - 1 + 1e-6, ratio)
    below = np.minimum(position.astype(int), nz - 2)
    alpha = (position - below).astype(np.float32)
    new_scan = (
        scan_grid[:, :, below] * (1 - alpha)[None, None, :, None]
        + scan_grid[:, :, below + 1] * alpha[None, None, :, None]
    )
    new_tx = tx_grid[:, :, below] * (1 - alpha) + tx_grid[:, :, below + 1] * alpha
    new_shape = (nx, ny, len(position))
    return (
        np.ascontiguousarray(new_scan.reshape(-1, 3), np.float32),
        np.ascontiguousarray(new_tx.reshape(-1), np.float32),
        new_shape,
    )


class Bench:
    """The fixture on the device, the options, and the results so far."""

    def __init__(self, args):
        self.args = args
        with np.load(args.fixture, allow_pickle=False) as npz:
            fixture = {key: npz[key] for key in npz.files}
        self.meta = json.loads(str(fixture["meta_json"]))
        self.kwargs = {key: self.meta[key] for key in BEAMFORM_KWARGS}
        self.volume_shape = tuple(int(n) for n in fixture["volume_shape"])
        self.channel_np = fixture["channel_data"][0]
        self.scan_np = fixture["scan_coords_m"]
        self.tx_np = fixture["tx_arrivals_s"][0]
        self.rx = cp.asarray(fixture["rx_coords_m"])
        self.scan = cp.asarray(self.scan_np)
        self.tx = cp.asarray(self.tx_np)

        props = cp.cuda.runtime.getDeviceProperties(0)
        head = self.channel_np[:64].real
        self.results = {
            "gpu": props["name"].decode(),
            "compute_capability": f"{props['major']}.{props['minor']}",
            "sm_count": props["multiProcessorCount"],
            "total_mem_gb": props["totalGlobalMem"] / 2**30,
            "mach": getattr(__import__("mach"), "__version__", "?"),
            "fixture": {
                "grid": self.volume_shape,
                "n_rx": int(self.rx.shape[0]),
                "n_s": int(self.channel_np.shape[1]),
                "kw": self.kwargs,
                "integer_within_2048": bool(np.abs(head).max() <= 2048 and (head == np.round(head)).all()),
            },
            "parts": {},
        }
        if os.path.exists(args.out):
            with open(args.out) as f:
                self.results["parts"] = json.load(f).get("parts", {})

    def record(self, part: str, rows: list) -> None:
        print(part, json.dumps(rows[-1]), flush=True)
        self.results["parts"][part] = rows
        with open(self.args.out, "w") as f:
            json.dump(self.results, f, indent=1)

    def compare(self, channel, scan=None, tx=None, **options):
        scan = self.scan if scan is None else scan
        tx = self.tx if tx is None else tx
        return time_precisions(
            channel, self.rx, scan, tx, self.kwargs, self.args.iters, self.args.fp32_iters, **options
        )

    def frames(self) -> None:
        rows = []
        for n_frames in ENSEMBLE_SIZES:
            channel = cp.asarray(with_n_frames(self.channel_np, n_frames))
            row = self.compare(channel)
            rows.append(row)
            self.record("frames", rows)
            del channel
            free_device_memory()

    def sweep(self) -> None:
        rows = []
        channel = cp.asarray(with_n_frames(self.channel_np, self.args.sweep_frames))
        depth_step_m = float(self.scan_np[1, 2] - self.scan_np[0, 2])
        native_samples_per_voxel = 2 * self.meta["sampling_freq_hz"] * depth_step_m / self.meta["sound_speed_m_s"]
        for ratio in DEPTH_STEP_RATIOS:
            scan, tx, shape = resample_depth(self.scan_np, self.tx_np, self.volume_shape, ratio)
            row = self.compare(channel, cp.asarray(scan), cp.asarray(tx))
            row.update(ratio=ratio, samples_per_voxel=native_samples_per_voxel * ratio, grid=shape)
            rows.append(row)
            self.record("sweep", rows)

    def data(self) -> None:
        rows = []
        cases = [("integer", 1.0), ("non-integer", NON_INTEGER_FACTOR), ("non-integer x1e6", NON_INTEGER_FACTOR * 1e6)]
        for name, factor in cases:
            channel = cp.asarray(with_n_frames(self.channel_np, 256)) * cp.float32(factor)
            row, ref, got = self.compare(channel, keep_outputs=True)
            row["data"] = name
            if self.args.save_dir and factor < 1e3:  # the I/Q, for the power Doppler comparison
                os.makedirs(self.args.save_dir, exist_ok=True)
                tag = name.replace("-", "")
                shape = np.asarray(self.volume_shape)
                np.savez(f"{self.args.save_dir}/fp32_{tag}.npz", iq=cp.asnumpy(ref), volume_shape=shape)
                np.savez(f"{self.args.save_dir}/fp16_{tag}.npz", iq=cp.asnumpy(got), volume_shape=shape)
            del ref, got, channel
            free_device_memory()
            rows.append(row)
            self.record("data", rows)

    def rf(self) -> None:
        rows = []
        kwargs = {**self.kwargs, "modulation_freq_hz": 0.0}
        for n_frames in [16, 64, 256, 512]:
            channel = cp.asarray(np.ascontiguousarray(with_n_frames(self.channel_np, n_frames).real))
            rows.append(
                time_precisions(channel, self.rx, self.scan, self.tx, kwargs, self.args.iters, self.args.fp32_iters)
            )
            self.record("rf", rows)
            del channel
            free_device_memory()

    def time_default_kernel(self, channel) -> float:
        """Median time in ms of the default kernel on the fixture's geometry."""
        median_ms, *_ = time_call(
            lambda: beamform(channel, self.rx, self.scan, self.tx, **self.kwargs), self.args.iters
        )
        return median_ms

    def synth(self) -> None:
        rows = []
        sizes = {
            "linear": {"n_depth": 512, "n_lines": (257, 1)},
            "sector": {"n_depth": 192, "n_elements": (32, 32), "n_lines": (65, 33)},
        }
        for kind, size in sizes.items():
            for samples_per_step in [0.25, 0.675, 1.0, 2.0, 4.0]:
                case = make_case(kind, n_frames=128, samples_per_step=samples_per_step, **size)
                channel, rx, scan, tx = case.arrays(cp)
                row = time_precisions(channel, rx, scan, tx, case.kwargs, self.args.iters, self.args.fp32_iters)
                row.update(kind=kind, samples_per_voxel=samples_per_step)
                rows.append(row)
                self.record("synth", rows)
                del channel
                free_device_memory()

    def mem(self) -> None:
        rows = []
        for n_frames, precision in [(256, Precision.FP16), (400, Precision.FP16), (400, Precision.FP32)]:
            channel = cp.asarray(with_n_frames(self.channel_np, n_frames))
            free_device_memory()
            out = beamform(channel, self.rx, self.scan, self.tx, precision=precision, **self.kwargs)
            cp.cuda.Stream.null.synchronize()
            free_bytes, total_bytes = cp.cuda.Device().mem_info
            rows.append({
                "n_frames": n_frames,
                "precision": precision.name.lower(),
                "input_bytes": int(channel.nbytes),
                "output_bytes": int(out.nbytes),
                "device_used_bytes": int(total_bytes - free_bytes),
                "device_total_bytes": int(total_bytes),
            })
            self.record("mem", rows)
            del channel, out
            free_device_memory()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--parts", default="frames,sweep,data,rf,synth,mem")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--fp32-iters", type=int, default=5)
    parser.add_argument("--sweep-frames", type=int, default=128)
    parser.add_argument("--save-dir", default="", help="save the I/Q of the data part here")
    args = parser.parse_args()

    bench = Bench(args)
    for part in args.parts.split(","):
        getattr(bench, part)()
    return 0


if __name__ == "__main__":
    sys.exit(main())
