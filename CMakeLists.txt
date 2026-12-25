cmake_minimum_required(VERSION 3.18...3.27)
# Override the project name to "mach" so we can import mach, even though the wheel is called "mach-beamform"
set(SKBUILD_PROJECT_NAME "mach")
# Prefer g++ compiler for C++ code
set(CMAKE_CXX_COMPILER g++)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CUDA CXX)

# https://github.com/wjakob/nanobind_example/blob/1c2a122/CMakeLists.txt
if (NOT SKBUILD)
  message(WARNING "\
  This CMake file is meant to be executed using 'scikit-build'. Running
  it directly will almost certainly not produce the desired result. If
  you are a user trying to install this package, please use the command
  below, which will install all necessary build dependencies, compile
  the package in an isolated environment, and then install it.
  =====================================================================
    pip install .
  =====================================================================
  If you are a software developer, and this is your own package, then
  it is usually much more efficient to install the build dependencies
  in your environment once and use the following command that avoids
  a costly creation of a new virtual environment at every compilation:
  =====================================================================
    pip install 'nanobind>=3.0.1,<4' scikit-build-core[pyproject]
    pip install --no-build-isolation -ve .
  =====================================================================
  You may optionally add -Ceditable.rebuild=true to auto-rebuild when
  the package is imported. Otherwise, you need to re-run the above
  after editing C++ files.")
endif()


# search for Python >= 3.11 including the Development.Module component required by nanobind
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)

# set the build type to Release by default
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# find the nanobind package
find_package(nanobind CONFIG REQUIRED)

# CUDA requires C++11 or newer
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set CUDA compilation flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS_INIT} ${CMAKE_CUDA_FLAGS}")
# includes details about register usage and shared memory for each kernel.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --ptxas-options=-v")
# debug info
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --generate-line-info")
# Build native SASS for every GPU we deploy on. Shipping a native cubin per
# arch avoids relying on PTX JIT at load time -- a JIT only happens when no
# cubin matches the device, and it requires a driver at least as new as the
# build toolkit.
# https://developer.nvidia.com/cuda/gpus
# A cubin also runs on later GPUs with the same major version (sm_100 -> sm_103,
# sm_120 -> sm_121), which keeps every supported GPU on native code and lets
# users run any CUDA 13.x driver (minor version compatibility).
# CUDAARCHS (CMake's environment variable for this list) narrows it, e.g. CUDAARCHS=89 for a
# fast development build. It is read here because CMake itself only reads it on the first
# configure of a build directory.
if(DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES $ENV{CUDAARCHS})
else()
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90 100 110 120)
endif()

# nanobind requires GCC 8+
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 8.0)
        message(FATAL_ERROR "g++ version must be at least 8.0 for nanobind!")
    endif()
endif()

# Check minimum CUDA compiler version (cuda::buffer needs the CCCL 3.2+ bundled with 13.2)
set(NVCC_MIN_VERSION 13.2)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS ${NVCC_MIN_VERSION})
    message(FATAL_ERROR "NVCC (CUDA compiler) version must be at least ${NVCC_MIN_VERSION}!")
endif()

# Parse NVCC version to get major.minor components
set(NVCC_VERSION_STR "${CMAKE_CUDA_COMPILER_VERSION}")
string(REGEX MATCH "^([0-9]+)\\.([0-9]+)" _ "${NVCC_VERSION_STR}")
set(NVCC_MAJOR ${CMAKE_MATCH_1})
set(NVCC_MINOR ${CMAKE_MATCH_2})

message(STATUS "Parsed NVCC version: major=${NVCC_MAJOR}, minor=${NVCC_MINOR}")

# Validate parsing worked
if(NOT DEFINED NVCC_MAJOR OR NOT DEFINED NVCC_MINOR)
    message(FATAL_ERROR "Failed to parse NVCC version '${NVCC_VERSION_STR}'. Expected format: X.Y")
endif()

# Add vendor directory to include paths
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src/${SKBUILD_PROJECT_NAME}/vendor)

# Build the nanobind module with the CUDA kernel
nanobind_add_module(
  # Name of the extension
  _cuda_impl

  # Build libnanobind statically and merge it into the
  # extension (which itself remains a shared library)
  NB_STATIC

  # Source code
  src/${SKBUILD_PROJECT_NAME}/kernel.cu
)

# Pass CUDA version information as compiler definitions
target_compile_definitions(_cuda_impl PRIVATE
    NVCC_VERSION_STR="${NVCC_VERSION_STR}"
    NVCC_MAJOR=${NVCC_MAJOR}
    NVCC_MINOR=${NVCC_MINOR}
)

# Pass the GPU architectures with native cubins to the driver compatibility check,
# as one space-separated string: target_compile_definitions splits CMake lists on ";"
# and nvcc splits -D values on ",".
string(REPLACE ";" " " MACH_CUDA_SASS_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
target_compile_definitions(_cuda_impl PRIVATE MACH_CUDA_SASS_ARCHS="${MACH_CUDA_SASS_ARCHS}")

# install the CUDA module
install(TARGETS _cuda_impl LIBRARY DESTINATION ${SKBUILD_PROJECT_NAME})
