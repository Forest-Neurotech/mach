#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_math.h> // float2 lerp

#include <iostream>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <sstream>
#include <string>

// cuda::buffer (RAII, stream-ordered device memory) needs CCCL >= 3.2, bundled with nvcc 13.2+
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/stream_ref>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "das_plan.cuh"
#include "device_check.cuh"

namespace nb = nanobind;
using namespace nb::literals;

/**
 * @brief Helper function to convert ndarray shape to string representation
 * @tparam ArrayType Any nanobind ndarray type
 * @param array The ndarray to get shape from
 * @return String representation of shape like "[dim0, dim1, dim2]"
 */
template<typename ArrayType>
std::string shape_to_string(const ArrayType& array) {
    std::string result = "[";
    for (size_t i = 0; i < array.ndim(); ++i) {
        if (i > 0) result += ", ";
        result += std::to_string(array.shape(i));
    }
    result += "]";
    return result;
}

/**
 * @brief Check the dimensions of the input arrays
 */
template<typename SensorArrayType, typename CoordArrayType, typename TransmitArrayType, typename OutputArrayType>
void check_dimensions(
    const SensorArrayType& channel_data,
    const CoordArrayType& rx_coords_m,
    const CoordArrayType& scan_coords_m,
    const TransmitArrayType& tx_wave_arrivals_s,
    const OutputArrayType& out,
    size_t n_receive_elements,
    size_t n_samples,
    size_t n_output_voxels,
    size_t n_frames
) {
    // Validate dimensions
    if ((n_receive_elements != channel_data.shape(0)) || (n_receive_elements != rx_coords_m.shape(0))) {
        std::string error_msg = "Dimension mismatch in receive elements:\n";
        error_msg += "  Expected n_receive_elements: " + std::to_string(n_receive_elements) + "\n";
        error_msg += "  channel_data.shape: " + shape_to_string(channel_data) + "\n";
        error_msg += "  rx_coords_m.shape: " + shape_to_string(rx_coords_m) + "\n";
        error_msg += "→ channel_data.shape[0] and rx_coords_m.shape[0] must both equal n_receive_elements";
        throw std::runtime_error(error_msg);
    }
    if ((n_output_voxels != tx_wave_arrivals_s.shape(0)) || (n_output_voxels != scan_coords_m.shape(0)) || (n_output_voxels != out.shape(0))) {
        std::string error_msg = "Dimension mismatch in output voxels:\n";
        error_msg += "  Expected n_output_voxels: " + std::to_string(n_output_voxels) + "\n";
        error_msg += "  scan_coords_m.shape: " + shape_to_string(scan_coords_m) + "\n";
        error_msg += "  tx_wave_arrivals_s.shape: " + shape_to_string(tx_wave_arrivals_s) + "\n";
        error_msg += "  out.shape: " + shape_to_string(out) + "\n";
        error_msg += "→ scan_coords_m.shape[0], tx_wave_arrivals_s.shape[0], and out.shape[0] must all equal n_output_voxels";
        throw std::runtime_error(error_msg);
    }
    if (n_frames != channel_data.shape(2) || n_frames != out.shape(1)) {
        std::string error_msg = "Dimension mismatch in frames:\n";
        error_msg += "  Expected n_frames: " + std::to_string(n_frames) + "\n";
        error_msg += "  channel_data.shape: " + shape_to_string(channel_data) + "\n";
        error_msg += "  out.shape: " + shape_to_string(out) + "\n";
        error_msg += "→ channel_data.shape[2] and out.shape[1] must both equal n_frames";
        throw std::runtime_error(error_msg);
    }
}

/**
 * @brief Check device types of multiple arrays, validate supported devices, and issue performance warnings
 *
 * This function validates that all arrays are on supported devices (CPU or CUDA only),
 * determines the device distribution, and issues appropriate performance warnings.
 *
 * @tparam Arrays... Variadic array types
 * @param arrays... The arrays to check
 * @return int number of arrays on CPU
 * @throws std::runtime_error if any array is on an unsupported device
 */
template<typename... Arrays>
int check_devices(const Arrays&... arrays) {
    int cpu_count = 0;

    auto check_single_device = [&](const auto& array) {
        uint32_t device_type = array.device_type();

        // Validate supported device types
        if (device_type == nb::device::cpu::value) {
            cpu_count++;
        } else if (device_type == nb::device::cuda::value) {
            // do nothing
        } else {
            throw std::runtime_error(
                "Found input array on device: " + std::to_string(device_type) + ". Only CPU and CUDA devices are supported."
            );
        }
    };

    // Actually call the lambda function on each array
    (check_single_device(arrays), ...);

    return cpu_count;
}

/**
 * @brief Main beamforming function that processes ultrasound data on the GPU
 *
 * This function automatically detects the device location of input arrays and handles
 * CPU<->GPU copying as needed.
 *
 *  This function implements delay-and-sum beamforming with the following features:
 * - Dynamic aperture growth based on F-number
 * - Cosine apodization with adjustable taper width
 * - Support for both RF and IQ data
 * - Multi-frame processing
 * - Configurable interpolation (nearest neighbor or linear)
 *
 *
 * @tparam DataType Either float (for RF data) or std::complex<float> (for I/Q data)
 * @param channel_data Input sensor data (I/Q or RF) [n_receive_elements, n_samples, n_frames]
 * @param rx_coords_m Receive element positions [n_receive_elements, 3] (in meters)
 * @param scan_coords_m Output voxel positions [n_output_voxels, 3] (in meters)
 * @param tx_wave_arrivals_s Transmit delays for each voxel [n_output_voxels] (in seconds)
 * @param out Output beamformed data [n_output_voxels, n_frames]
 * @param f_number F-number for aperture growth control
 * @param rx_start_s Receive start time offset (seconds, corresponds to t0 in biomecardio.com/publis/ultrasonics21.pdf)
 * @param sampling_freq_hz Sampling frequency (Hz)
 * @param sound_speed_m_s Speed of sound in medium (meters/second)
 * @param modulation_freq_hz Modulation frequency (Hz)
 * @param tukey_alpha Tukey window alpha for apodization (0=no apodization, 1=full apodization)
 * @param interp_type Interpolation method for sensor data sampling
 * @param precision Precision of the channel data inside the kernel
 * @param stream_handle CUDA stream handle (cudaStream_t as an integer; 0 is the legacy default stream).
 *        If all arrays are on CUDA, the call returns after queuing the kernel on this stream.
 *        If any array is on the CPU, the call waits for this stream before returning.
 */
template<typename DataType>
void beamform(
    nb::ndarray<const DataType, nb::ndim<3>, nb::c_contig> channel_data,
    nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig> rx_coords_m,
    nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig> scan_coords_m,
    nb::ndarray<const float, nb::ndim<1>, nb::c_contig> tx_wave_arrivals_s,
    nb::ndarray<DataType, nb::ndim<2>, nb::c_contig> out,
    float f_number,
    float rx_start_s,
    float sampling_freq_hz,
    float sound_speed_m_s,
    float modulation_freq_hz,
    float tukey_alpha,
    InterpolationType interp_type,
    Precision precision,
    uintptr_t stream_handle,
    bool wait
) {
    static_assert(std::is_same_v<DataType, float> || std::is_same_v<DataType, std::complex<float>>,
                  "DataType must be float (for RF data) or std::complex<float> (for I/Q data). "
                  "Other types like double/double2 or half/half2 would require kernel modifications.");

    // Extract dimensions from arrays
    size_t n_receive_elements = rx_coords_m.shape(0);
    size_t n_samples = channel_data.shape(1);
    size_t n_output_voxels = scan_coords_m.shape(0);
    size_t n_frames = out.shape(1);

    check_dimensions(channel_data, rx_coords_m, scan_coords_m, tx_wave_arrivals_s, out,
        n_receive_elements, n_samples, n_output_voxels, n_frames);
    int cpu_count = check_devices(channel_data, rx_coords_m, scan_coords_m, tx_wave_arrivals_s, out);


    if (cpu_count > 0) {
        // Use PyErr_WarnEx directly instead of Python warnings module
        // This is more reliable across different binding libraries
        std::string warning_msg = "Found " + std::to_string(cpu_count) + " input array(s) on CPU. " +
                                  "This will add latency due to CPU<->GPU memory transfers. " +
                                  "For optimal performance with CUDA beamforming, move arrays to GPU using cupy, jax, or similar.";
        if (PyErr_WarnEx(PyExc_UserWarning, warning_msg.c_str(), 1) < 0) {
            // Warning was converted to exception by warning filters - let it propagate
            // This respects Python's warning filter configuration (e.g., -W error)
            // https://docs.python.org/3/c-api/exceptions.html
            throw nb::python_error();
        }
    }

    // Release the GIL because nothing below touches Python objects.
    nb::gil_scoped_release release;

    requireSupportedDevice();

    // If all arrays are already on CUDA, use the direct kernel call
    bool all_cuda = (cpu_count == 0);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

    if (all_cuda) {
        // All arrays are on GPU - use direct kernel call
        const float3* d_rx_coords_m = reinterpret_cast<const float3*>(rx_coords_m.data());
        const float3* d_scan_coords_m = reinterpret_cast<const float3*>(scan_coords_m.data());
        const float* d_tx_arrivals_s = tx_wave_arrivals_s.data();

        if constexpr (std::is_same_v<DataType, std::complex<float>>) {
            const float2* d_channel_data = reinterpret_cast<const float2*>(channel_data.data());
            float2* d_out = reinterpret_cast<float2*>(out.data());
            _beamform_impl<float2>(d_channel_data, d_rx_coords_m, d_scan_coords_m, d_tx_arrivals_s, d_out,
                n_receive_elements, n_samples, n_output_voxels, n_frames,
                f_number, rx_start_s, sampling_freq_hz, sound_speed_m_s, modulation_freq_hz, tukey_alpha, interp_type, precision, stream);
        } else if constexpr (std::is_same_v<DataType, float>) {
            const float* d_channel_data = channel_data.data();
            float* d_out = out.data();
            _beamform_impl<float>(d_channel_data, d_rx_coords_m, d_scan_coords_m, d_tx_arrivals_s, d_out,
                n_receive_elements, n_samples, n_output_voxels, n_frames,
                f_number, rx_start_s, sampling_freq_hz, sound_speed_m_s, modulation_freq_hz, tukey_alpha, interp_type, precision, stream);
        }
        if (wait) {
            checkCudaErrors(cudaStreamSynchronize(stream));
        }
        return;
    }

    // RAII GPU device memory for arrays that start on CPU. Buffers are allocated
    // uninitialized from the device's default memory pool and freed, stream-ordered,
    // when they go out of scope. CCCL raises that pool's release threshold, so freed
    // memory stays cached for reuse by later calls in this process.
    // Copies, kernel, and frees all run on the caller's stream.
    const cuda::stream_ref stream_ref{stream};
    int device_id = 0;
    checkCudaErrors(cudaGetDevice(&device_id));
    // CCCL allocates through the driver API, which needs a current context. If this is the
    // process's first CUDA call (e.g. NumPy-only inputs), none exists yet; since CUDA 12,
    // cudaSetDevice initializes the device's primary context and makes it current.
    checkCudaErrors(cudaSetDevice(device_id));
    auto pool = cuda::device_default_memory_pool(cuda::device_ref{device_id});  // non-owning ref

    std::optional<cuda::device_buffer<DataType>> d_unique_channel_data;
    std::optional<cuda::device_buffer<float3>> d_unique_rx_coords_m;
    std::optional<cuda::device_buffer<float3>> d_unique_scan_coords_m;
    std::optional<cuda::device_buffer<float>> d_unique_tx_arrivals_s;
    std::optional<cuda::device_buffer<DataType>> d_unique_out;

    // Allocate memory only for CPU arrays
    if (channel_data.device_type() == nb::device::cpu::value) {
        d_unique_channel_data = cuda::make_buffer<DataType>(stream_ref, pool, channel_data.size(), cuda::no_init);
        checkCudaErrors(cudaMemcpyAsync(d_unique_channel_data->data(), channel_data.data(), channel_data.nbytes(), cudaMemcpyHostToDevice, stream));
    }
    if (rx_coords_m.device_type() == nb::device::cpu::value) {
        d_unique_rx_coords_m = cuda::make_buffer<float3>(stream_ref, pool, n_receive_elements, cuda::no_init);
        checkCudaErrors(cudaMemcpyAsync(d_unique_rx_coords_m->data(), rx_coords_m.data(), rx_coords_m.nbytes(), cudaMemcpyHostToDevice, stream));
    }
    if (scan_coords_m.device_type() == nb::device::cpu::value) {
        d_unique_scan_coords_m = cuda::make_buffer<float3>(stream_ref, pool, n_output_voxels, cuda::no_init);
        checkCudaErrors(cudaMemcpyAsync(d_unique_scan_coords_m->data(), scan_coords_m.data(), scan_coords_m.nbytes(), cudaMemcpyHostToDevice, stream));
    }
    if (tx_wave_arrivals_s.device_type() == nb::device::cpu::value) {
        d_unique_tx_arrivals_s = cuda::make_buffer<float>(stream_ref, pool, tx_wave_arrivals_s.size(), cuda::no_init);
        checkCudaErrors(cudaMemcpyAsync(d_unique_tx_arrivals_s->data(), tx_wave_arrivals_s.data(), tx_wave_arrivals_s.nbytes(), cudaMemcpyHostToDevice, stream));
    }
    if (out.device_type() == nb::device::cpu::value) {
        d_unique_out = cuda::make_buffer<DataType>(stream_ref, pool, out.size(), cuda::no_init);
        checkCudaErrors(cudaMemsetAsync(d_unique_out->data(), 0, out.nbytes(), stream));
    }

    // If the array was manually copied to GPU device memory, use the device memory pointer
    // else use the nanobind array data, which was already on GPU device memory
    const DataType* d_channel_data = d_unique_channel_data ? d_unique_channel_data->data() : channel_data.data();
    const float3* d_rx_coords_m = d_unique_rx_coords_m ? d_unique_rx_coords_m->data() : reinterpret_cast<const float3*>(rx_coords_m.data());
    const float3* d_scan_coords_m = d_unique_scan_coords_m ? d_unique_scan_coords_m->data() : reinterpret_cast<const float3*>(scan_coords_m.data());
    const float* d_tx_arrivals_s = d_unique_tx_arrivals_s ? d_unique_tx_arrivals_s->data() : tx_wave_arrivals_s.data();
    DataType* d_out = d_unique_out ? d_unique_out->data() : out.data();
    if constexpr (std::is_same_v<DataType, std::complex<float>>) {
        _beamform_impl<float2>(
            reinterpret_cast<const float2*>(d_channel_data),
            d_rx_coords_m,
            d_scan_coords_m,
            d_tx_arrivals_s,
            reinterpret_cast<float2*>(d_out),
            n_receive_elements,
            n_samples,
            n_output_voxels,
            n_frames,
            f_number,
            rx_start_s,
            sampling_freq_hz,
            sound_speed_m_s,
            modulation_freq_hz,
            tukey_alpha,
            interp_type,
            precision,
            stream
        );
    } else if constexpr (std::is_same_v<DataType, float>) {
        _beamform_impl<float>(
            reinterpret_cast<const float*>(d_channel_data),
            d_rx_coords_m,
            d_scan_coords_m,
            d_tx_arrivals_s,
            reinterpret_cast<float*>(d_out),
            n_receive_elements,
            n_samples,
            n_output_voxels,
            n_frames,
            f_number,
            rx_start_s,
            sampling_freq_hz,
            sound_speed_m_s,
            modulation_freq_hz,
            tukey_alpha,
            interp_type,
            precision,
            stream
        );
    }

    // Copy results back to CPU if needed
    if (out.device_type() == nb::device::cpu::value) {
        checkCudaErrors(cudaMemcpyAsync(out.data(), d_out, out.nbytes(), cudaMemcpyDeviceToHost, stream));
    }
    // Wait so CPU inputs (including temporaries from the Python wrapper) may be freed
    // and a CPU output is complete when the call returns.
    checkCudaErrors(cudaStreamSynchronize(stream));
}

NB_MODULE(_cuda_impl, m) {
    m.doc() = "CUDA-accelerated ultrasound beamforming with nanobind";

    // Expose essential build-time version information
    m.attr("__nvcc_version__") = NVCC_VERSION_STR;

    // Perform compatibility checks at import time (warns if incompatible)
    checkCudaDriverCompatibility();
    checkComputeCapability();

    // CCCL reports allocation failure as cuda::cuda_error (a std::runtime_error);
    // surface out-of-memory as MemoryError.
    // Other CUDA errors keep nanobind's default mapping to RuntimeError.
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const cuda::cuda_error& e) {
            if (e.status() != cudaErrorMemoryAllocation) {
                throw;
            }
            PyErr_SetString(PyExc_MemoryError, e.what());
        }
    });

    // Export InterpolationType enum to Python
    nb::enum_<InterpolationType>(m, "InterpolationType")
        .value("NearestNeighbor", InterpolationType::NearestNeighbor, "Use nearest neighbor interpolation (fastest)")
        .value("Linear", InterpolationType::Linear, "Use linear interpolation (default, good balance)")
        .export_values();

    // A Precision.FP16 / Precision.FP32 argument: a string is a TypeError, as for InterpolationType
    nb::enum_<Precision>(m, "Precision")
        .value("FP16", Precision::FP16, "Channel data in half precision (default; exact for integers of up to 12 bits)")
        .value("FP32", Precision::FP32, "Channel data with their rounding residuals (about 1.5x the run time)");

    // Overloaded GPU beamform functions - nanobind automatically handles dispatch based on argument types
    m.def("beamform", &beamform<std::complex<float>>,
        "channel_data"_a.noconvert(),
        "rx_coords_m"_a.noconvert(),
        "scan_coords_m"_a.noconvert(),
        "tx_wave_arrivals_s"_a.noconvert(),
        "out"_a.noconvert(),
        "f_number"_a,
        "rx_start_s"_a,
        "sampling_freq_hz"_a,
        "sound_speed_m_s"_a,
        "modulation_freq_hz"_a,
        "tukey_alpha"_a = 0.5f,
        "interp_type"_a = InterpolationType::Linear,
        "precision"_a = Precision::FP16,
        "stream"_a = 0,
        "wait"_a = true);

    m.def("beamform", &beamform<float>,
        "channel_data"_a.noconvert(),
        "rx_coords_m"_a.noconvert(),
        "scan_coords_m"_a.noconvert(),
        "tx_wave_arrivals_s"_a.noconvert(),
        "out"_a.noconvert(),
        "f_number"_a,
        "rx_start_s"_a,
        "sampling_freq_hz"_a,
        "sound_speed_m_s"_a,
        "modulation_freq_hz"_a = 0.0f,
        "tukey_alpha"_a = 0.5f,
        "interp_type"_a = InterpolationType::Linear,
        "precision"_a = Precision::FP16,
        "stream"_a = 0,
        "wait"_a = true);
}
