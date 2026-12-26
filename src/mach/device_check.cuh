/**
 * @file device_check.cuh
 * @brief Checks of the CUDA driver and the GPU's compute capability: warnings through Python at
 * import time, and requireSupportedDevice, which raises when a call reaches an unsupported GPU.
 */
#pragma once

#include <sstream>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <helper_cuda.h>

#include <nanobind/nanobind.h>

namespace nb = nanobind;

/**
 * @brief Whether this module contains a native cubin (SASS) that can run on a GPU
 *
 * MACH_CUDA_SASS_ARCHS is the CMAKE_CUDA_ARCHITECTURES list as a string (e.g. "80 86 ... 120").
 * A cubin for sm_XY runs on any GPU with the same major version X and minor >= Y.
 */
#ifndef MACH_CUDA_SASS_ARCHS
#define MACH_CUDA_SASS_ARCHS ""  // not built via CMake: assume no native cubin (warn conservatively)
#endif
static bool hasNativeCubin(int ccMajor, int ccMinor) {
    std::istringstream sassArchs(MACH_CUDA_SASS_ARCHS);
    for (int arch; sassArchs >> arch;) {
        if (arch / 10 == ccMajor && arch % 10 <= ccMinor) {
            return true;
        }
    }
    return false;
}

/**
 * @brief Check CUDA driver compatibility and warn if incompatible
 *
 * Under CUDA minor version compatibility, a module built with any CUDA 13.x toolkit
 * runs on any CUDA 13.x driver, provided the GPU has a native cubin. PTX JIT (used
 * when no cubin matches the GPU) needs a driver at least as new as the build toolkit.
 * https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html
 *
 * Issues a warning if no driver is found, if the driver's major version is older
 * than NVCC's, or if the driver's minor version is older and GPU 0 needs PTX JIT.
 */
static void checkCudaDriverCompatibility() {
    int driverVersion = 0;

    if (cudaDriverGetVersion(&driverVersion) != cudaSuccess || driverVersion == 0) {
        // cudaDriverGetVersion reports 0 when no driver is installed
        if (PyErr_WarnEx(
                PyExc_RuntimeWarning,
                "[mach] No NVIDIA driver was found. CUDA beamforming is unavailable.",
                1) < 0) {
            throw nb::python_error();
        }
        return;
    }

    // Use pre-parsed NVCC version (no runtime parsing needed!)
    constexpr int nvccMajor = NVCC_MAJOR;
    constexpr int nvccMinor = NVCC_MINOR;

    int driverMajor = driverVersion / 1000;
    int driverMinor = (driverVersion / 10) % 100;

    if ((driverMajor > nvccMajor) || (driverMajor == nvccMajor && driverMinor >= nvccMinor)) {
        return;
    }

    std::string reason;
    if (driverMajor == nvccMajor) {
        // Older minor version: fine if GPU 0 has a native cubin (minor version compatibility)
        cudaDeviceProp prop;
        int deviceCount = 0;
        if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0 ||
            cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
            hasNativeCubin(prop.major, prop.minor)) {
            return;
        }
        reason = " needs PTX JIT on this GPU (compute capability " +
                 std::to_string(prop.major) + "." + std::to_string(prop.minor) +
                 "), which requires a driver at least as new as NVCC " + NVCC_VERSION_STR + ".";
    } else {
        reason = " was built with NVCC " + std::string(NVCC_VERSION_STR) +
                 ", which needs a CUDA " + std::to_string(nvccMajor) + ".x driver.";
    }

    // Python-style warning that driver is too old
    std::string warning_msg =
        "[mach] CUDA driver version (" +
        std::to_string(driverMajor) + "." +
        std::to_string(driverMinor) +
        ") is too old: this module" + reason +
        " You may see kernel launch failures or crashes.\n" +
        "→ Please update your NVIDIA driver.";

    if (PyErr_WarnEx(PyExc_RuntimeWarning, warning_msg.c_str(), 1) < 0) {
        throw nb::python_error();
    }
}

// Minimum compute capability (Ampere): the oldest architecture in CMAKE_CUDA_ARCHITECTURES, and the
// first with the sparse tensor-core multiply that beamformKernel uses.
constexpr int MIN_COMPUTE_CAPABILITY_MAJOR = 8;

/**
 * @brief Raise if the current device is older than the minimum compute capability
 */
static void requireSupportedDevice() {
    int device_id = 0, major = 0, minor = 0;
    checkCudaErrors(cudaGetDevice(&device_id));
    checkCudaErrors(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id));
    checkCudaErrors(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_id));
    if (major < MIN_COMPUTE_CAPABILITY_MAJOR) {
        throw std::runtime_error(
            "Error: mach requires a GPU of compute capability " + std::to_string(MIN_COMPUTE_CAPABILITY_MAJOR) +
            ".0 or newer (NVIDIA Ampere / RTX 30-series onwards), but the current device has " +
            std::to_string(major) + "." + std::to_string(minor) + ".");
    }
}

/**
 * @brief Check compute capability and warn if too old
 *
 * Checks if the first GPU has sufficient compute capability for this module.
 * Issues a warning if the GPU is too old.
 */
static void checkComputeCapability() {
    // Minimum compute capability we compiled for (adjust based on your CMAKE_CUDA_ARCHITECTURES)
    constexpr int MIN_CC_MAJOR = MIN_COMPUTE_CAPABILITY_MAJOR;
    constexpr int MIN_CC_MINOR = 0;

    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0) {
        return; // Skip check if no devices or can't query
    }

    // Check device 0 (primary device)
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return; // Skip if can't get properties
    }

    if (prop.major < MIN_CC_MAJOR ||
        (prop.major == MIN_CC_MAJOR && prop.minor < MIN_CC_MINOR)) {
        std::string warning_msg =
            "[mach] GPU compute capability " +
            std::to_string(prop.major) + "." + std::to_string(prop.minor) +
            " is below the minimum required " +
            std::to_string(MIN_CC_MAJOR) + "." + std::to_string(MIN_CC_MINOR) +
            ". Kernels may fail to load.";

        if (PyErr_WarnEx(PyExc_RuntimeWarning, warning_msg.c_str(), 1) < 0) {
            throw nb::python_error();
        }
    }
}
