"""Validate one build of mach against another, over the synthetic cases of ``tests/tensor_cases.py``.

mach has one kernel, so its own tests cannot compare it with a second implementation. This tool
compares two *builds* instead: run it once in an environment holding the reference build, and once in
an environment holding the build under test.

    python tools/tensor_core/tc_validate.py dump --out reference.npz      # reference build
    python tools/tensor_core/tc_validate.py compare --ref reference.npz   # build under test

The reference may be any earlier commit. Commits up to ``efbaa8a`` still carry the original FP32
CUDA-core kernel; the tool uses it there (``compute_mode="fp32"``), which makes that commit an
independent reference. Later commits are dumped at ``Precision.FP32``.

``compare`` runs every case at both precisions. The bar is 1e-5 relative RMS, except 1e-3 for "fp16"
on data that half precision cannot hold exactly. It prints one JSON line and exits non-zero on failure.
"""

import argparse
import inspect
import json
import sys
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from tensor_cases import ValidationCase, validation_cases

import mach.kernel
from mach.kernel import InterpolationType, beamform

EXACT_BAR = 1e-5
FP16_BAR = 1e-3
HAS_FP32_KERNEL = "compute_mode" in inspect.signature(beamform).parameters


def precision_arg(name: str):
    """``beamform``'s ``precision`` for "fp16" or "fp32": the enum member, or the name on builds from before the enum."""
    return getattr(getattr(mach.kernel, "Precision", None), name.upper(), name)


def run(case: ValidationCase, **mode) -> np.ndarray:
    built = case.build()
    interp_type = InterpolationType.NearestNeighbor if case.nearest else InterpolationType.Linear
    out = beamform(*built.arrays(cp), interp_type=interp_type, **built.kwargs, **mode)
    return cp.asnumpy(out)


def dump(out_path: str) -> int:
    mode = {"compute_mode": "fp32"} if HAS_FP32_KERNEL else {"precision": precision_arg("fp32")}
    outputs = {case.name: run(case, **mode) for case in validation_cases()}
    np.savez(out_path, **outputs)
    print(
        json.dumps({
            "dumped": len(outputs),
            "mode": next(iter(mode)) + "=fp32",
            "gpu": cp.cuda.Device().compute_capability,
        })
    )
    return 0


def compare(ref_path: str) -> int:
    failures, worst = [], {"fp16": 0.0, "fp16_inexact_data": 0.0, "fp32": 0.0}
    cases = validation_cases()
    with np.load(ref_path) as reference:
        for case in cases:
            ref = reference[case.name]
            for precision in ("fp16", "fp32"):
                got = run(case, precision=precision_arg(precision))
                exact = precision == "fp32" or case.exact_in_fp16
                scale = float(np.linalg.norm(ref))
                if scale == 0.0:  # nothing in the aperture or the record: both must say so
                    error = float(np.abs(got).max())
                else:
                    error = float(np.linalg.norm(got - ref)) / scale
                key = precision if exact else "fp16_inexact_data"
                worst[key] = max(worst[key], error)
                if not np.isfinite(got).all() or error > (EXACT_BAR if exact else FP16_BAR):
                    failures.append({"case": case.name, "precision": precision, "rel_rms": error})
    summary = {"cases": 2 * len(cases), "failed": len(failures), "worst_rel_rms": worst, "failures": failures[:20]}
    print(json.dumps(summary))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("dump").add_argument("--out", required=True)
    commands.add_parser("compare").add_argument("--ref", required=True)
    args = parser.parse_args()
    return dump(args.out) if args.command == "dump" else compare(args.ref)


if __name__ == "__main__":
    sys.exit(main())
