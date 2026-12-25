# Tools for the tensor-core kernel

- **`tc_validate.py`** compares two builds of mach over the synthetic cases of `tests/tensor_cases.py`:
  three geometries, delay steps from 0.17 to 4 samples per point, every point order, 1 to 400 frames,
  seven data ranges, nearest and linear interpolation, and real RF data. mach has one kernel, so this is
  how a change to it is checked against an earlier commit:

  ```
  # in an environment built from the reference commit
  python tools/tensor_core/tc_validate.py dump --out reference.npz
  # in an environment built from the commit under test
  python tools/tensor_core/tc_validate.py compare --ref reference.npz
  ```

  Commits up to `efbaa8a` still carry the original FP32 CUDA-core kernel, which the tool uses there:
  an independent implementation to compare with.

- **`tc_bench.py`** times the kernel on a real acquisition at both precisions: ensemble sizes, the
  sampling-rate sweep, data ranges, RF, the synthetic geometries, and memory use.

- `pytest tests/test_tensor_core.py` checks what needs no second build: that results do not depend on
  the block size, the number of passes, the point order, the ensemble size or the array's device, and that
  the two precisions agree.
