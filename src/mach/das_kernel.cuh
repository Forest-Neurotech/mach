/**
 * @file das_kernel.cuh
 * @brief The delay-and-sum kernel: block configuration, sample interpolation and beamformKernel.
 */
#pragma once

#include <cstdint>

#include <cuda_runtime.h>
#include <helper_math.h> // float2 lerp

#include "das_geometry.cuh"

/**
 * @brief Interpolation types for sensor data sampling
 */
enum class InterpolationType {
    NearestNeighbor = 0,  ///< Use nearest neighbor (no interpolation)
    Linear = 1            ///< Use linear interpolation (default)
};

// CUDA block and cache configuration
#define DEFAULT_RECEIVE_ELEMENTS_BATCH_SIZE 140  // 8960 elements / 64 batches; might be able to increase to 150
#define DEFAULT_NUM_VOXELS_PER_BLOCK 8  // Tuned for large-scale beamforming with many frames
#define VOXELS_RECEIVE_ELEMENTS_BATCH_SIZE (DEFAULT_NUM_VOXELS_PER_BLOCK * DEFAULT_RECEIVE_ELEMENTS_BATCH_SIZE)
// Results in 140 * 8 * sizeof(float2) = 8960 bytes < 9.6kB, which is the max shared memory per block for max-occupancy

// Some extra-tuning parameters for small-frame-count beamforming (i.e. not ensembles)
// Keep VOXELS_RECEIVE_ELEMENTS_BATCH_SIZE constant, and adjust voxels_per_block and receive_elements_batch_size
#define MAX_FRAME_THREADS_PER_BLOCK 32
#define MIN_THREADS_PER_BLOCK 32
#ifndef CACHE_CONFIG
#define CACHE_CONFIG cudaFuncCachePreferEqual
#endif

/**
 * @brief Template function for nearest neighbor interpolation with bounds checking
 * @tparam DataType Either float or float2
 * @param channel_data Pointer to sensor data
 * @param sample_idx Floating point sample index
 * @param receive_element_idx Index of receive element
 * @param frame_idx Index of frame
 * @param n_samples Number of samples per element
 * @param n_frames Number of frames
 * @param[out] is_valid Whether the sample is within bounds
 * @return Interpolated sensor sample (undefined if is_valid is false)
 */
template<typename DataType>
__device__ __forceinline__ DataType interpolate_nearest(
    const DataType* const __restrict__ channel_data,
    float sample_idx,
    uint32_t receive_element_idx,
    uint32_t frame_idx,
    uint32_t n_samples,
    uint32_t n_frames,
    bool& is_valid
) {
    // For nearest neighbor, check if rounded sample is in bounds
    if ((sample_idx < -0.5f) || (sample_idx > (n_samples - 0.5f))) {
        is_valid = false;
        return DataType{};  // Return default-constructed value (won't be used)
    }

    const unsigned int sample_idx_round = __float2uint_rn(sample_idx);  // Round to nearest
    DEBUG_ASSERT(sample_idx_round < n_samples);  // Verify sample index is in bounds
    const uint32_t channel_data_idx = receive_element_idx * n_samples * n_frames +
                                     sample_idx_round * n_frames +
                                     frame_idx;
    DEBUG_ASSERT(channel_data_idx < static_cast<uint64_t>(n_samples) * n_frames * (receive_element_idx + 1));  // Verify channel data index is in bounds

    is_valid = true;
    return channel_data[channel_data_idx];
}

/**
 * @brief Template function for linear interpolation with bounds checking
 * @tparam DataType Either float or float2
 * @param channel_data Pointer to sensor data
 * @param sample_idx Floating point sample index
 * @param receive_element_idx Index of receive element
 * @param frame_idx Index of frame
 * @param n_samples Number of samples per element
 * @param n_frames Number of frames
 * @param[out] is_valid Whether the sample is within bounds
 * @return Interpolated sensor sample (undefined if is_valid is false)
 */
template<typename DataType>
__device__ __forceinline__ DataType interpolate_linear(
    const DataType* const __restrict__ channel_data,
    float sample_idx,
    uint32_t receive_element_idx,
    uint32_t frame_idx,
    uint32_t n_samples,
    uint32_t n_frames,
    bool& is_valid
) {
    // For linear interpolation, check if floor/ceil samples are in bounds
    if ((sample_idx < 0.0f) || (sample_idx > (n_samples - 1))) {
        is_valid = false;
        return DataType{};  // Return default-constructed value (won't be used)
    }

    const unsigned int sample_idx_floor = __float2uint_rd(sample_idx);
    const unsigned int sample_idx_ceil = __float2uint_ru(sample_idx);
    const float lerp_alpha = sample_idx - (float)sample_idx_floor;

    DEBUG_ASSERT(sample_idx_floor < n_samples);  // Verify floor sample index is in bounds
    DEBUG_ASSERT(sample_idx_ceil < n_samples);   // Verify ceil sample index is in bounds

    const uint32_t channel_data_idx_floor = receive_element_idx * n_samples * n_frames +
                                           sample_idx_floor * n_frames +
                                           frame_idx;
    const uint32_t channel_data_idx_ceil = receive_element_idx * n_samples * n_frames +
                                          sample_idx_ceil * n_frames +
                                          frame_idx;

    DEBUG_ASSERT(channel_data_idx_floor < static_cast<uint64_t>(n_samples) * n_frames * (receive_element_idx + 1));  // Verify floor channel data index is in bounds
    DEBUG_ASSERT(channel_data_idx_ceil < static_cast<uint64_t>(n_samples) * n_frames * (receive_element_idx + 1));   // Verify ceil channel data index is in bounds

    is_valid = true;
    return lerp(channel_data[channel_data_idx_floor], channel_data[channel_data_idx_ceil], lerp_alpha);
}

/**
 * @brief Unified template function for interpolation dispatch with bounds checking
 * @tparam DataType Either float or float2
 * @tparam interpType Interpolation type (compile-time constant)
 * @param channel_data Pointer to sensor data
 * @param sample_idx Floating point sample index
 * @param receive_element_idx Index of receive element
 * @param frame_idx Index of frame
 * @param n_samples Number of samples per element
 * @param n_frames Number of frames
 * @param[out] is_valid Whether the sample is within bounds
 * @return Interpolated sensor sample (undefined if is_valid is false)
 */
template<typename DataType, InterpolationType interpType>
__device__ __forceinline__ DataType interpolate_sample(
    const DataType* const __restrict__ channel_data,
    float sample_idx,
    uint32_t receive_element_idx,
    uint32_t frame_idx,
    uint32_t n_samples,
    uint32_t n_frames,
    bool& is_valid
) {
    if constexpr (interpType == InterpolationType::NearestNeighbor) {
        return interpolate_nearest<DataType>(channel_data, sample_idx, receive_element_idx, frame_idx, n_samples, n_frames, is_valid);
    } else if constexpr (interpType == InterpolationType::Linear) {
        return interpolate_linear<DataType>(channel_data, sample_idx, receive_element_idx, frame_idx, n_samples, n_frames, is_valid);
    }
}

/**
 * Calculate the number of voxels to process per block based on frame count.
 * For small frame counts (< 4), we increase voxels_per_block to maintain at least MIN_THREADS_PER_BLOCK threads.
 * For larger frame counts, we use DEFAULT_NUM_VOXELS_PER_BLOCK for optimal performance.
 *
 * @param frames_per_block Number of frames to process in this block
 * @return Number of voxels to process per block
 */
static inline __host__ __device__ int calculate_voxels_per_block(int frames_per_block) {
    // For small frame counts, increase voxels to maintain minimum thread count
    // For larger frame counts, use default voxels for optimal performance
    DEBUG_ASSERT(frames_per_block > 0);
    return max((MIN_THREADS_PER_BLOCK + frames_per_block - 1) / frames_per_block, DEFAULT_NUM_VOXELS_PER_BLOCK);
}

/**
 * Calculate the number of receive elements to process per batch based on voxels per block.
 * This maintains constant shared memory usage by scaling inversely with voxels_per_block.
 *
 * @param voxels_per_block Number of voxels being processed in this block
 * @return Number of receive elements to process per batch
 */
static inline __host__ __device__ int calculate_receive_elements_batch_size(int voxels_per_block) {
    // Scale receive elements inversely with voxels to maintain constant shared memory usage
    DEBUG_ASSERT(voxels_per_block > 0);
    return VOXELS_RECEIVE_ELEMENTS_BATCH_SIZE / voxels_per_block;
}

/**
 * @brief CUDA kernel for delay-and-sum beamforming.
 *
 * This kernel processes ultrasound sensor data for multiple voxels and frames simultaneously.
 * Each thread processes specific frames and receive elements for a particular voxel.
 *
 * Thread Organization:
 * - Thread block dimensions: (frames, voxels) with adaptive sizing
 * - Grid dimensions: (voxel_batches_x, voxel_batches_y, receive_element_batches)
 * - Each block processes VOXELS_RECEIVE_ELEMENTS_BATCH_SIZE voxels * receive elements
 *   By default, this is 8 voxels * 140 receive elements = 1120, although this scales
 *   to increase thread count if needed.
 *
 * Memory Access Patterns:
 * - Shared memory for delay/apodization tables (reused across frames)
 * - Coalesced memory access to sensor data
 * - Atomic operations for output accumulation across receive element batches
 *
 * @tparam DataType Either float (for RF data) or float2 (for I/Q data)
 * @tparam UseApodization Whether to apply Tukey window apodization
 * @tparam interpType Interpolation method for sensor data sampling
 * @param channel_data Input sensor data [n_receive_elements][n_samples][n_frames] (DataType)
 * @param n_frames Number of frames in channel_data (C-contiguous dimension)
 * @param n_receive_elements Number of receive elements
 * @param n_samples Number of time samples per element
 * @param rx_coords_m Receive element positions [n_receive_elements] (float3 x,y,z in meters)
 * @param output_voxels_xyz Output voxel positions [n_output_voxels] (float3 x,y,z in meters)
 * @param tx_arrival_delays Transmit delays for each voxel [n_output_voxels] (in seconds)
 * @param beamformed Output beamformed data [n_output_voxels][n_frames] (DataType)
 * @param sampling_freq_hz Sampling frequency (Hz)
 * @param inv_sound_speed_m_s Inverse of speed of sound in medium (seconds/meters)
 * @param modulation_freq_hz Modulation frequency (Hz); usually the transmit center-frequency if IQ data was demodulated, 0 if RF data
 * @param f_number F-number for aperture
 * @param tukey_alpha Alpha parameter for Tukey window apodization
 * @param rx_start_s acquisition start time, i.e.  offset (seconds, corresponds to t0 in biomecardio.com/publis/ultrasonics21.pdf)
 * @param n_output_voxels Number of output voxels
 * @param receive_elements_batch_size Number of receive elements to process per batch
 */
template<typename DataType, bool UseApodization, InterpolationType interpType>
__global__ void beamformKernel(
    const DataType* const __restrict__ channel_data,
    __grid_constant__ const uint32_t n_frames,
    __grid_constant__ const uint32_t n_receive_elements,
    __grid_constant__ const uint32_t n_samples,
    const float3* const __restrict__ rx_coords_m,
    const float3* const __restrict__ output_voxels_xyz,
    const float* const __restrict__ tx_arrival_delays,
    DataType* __restrict__ beamformed,
    __grid_constant__ const float sampling_freq_hz,
    __grid_constant__ const float inv_sound_speed_m_s,
    __grid_constant__ const float modulation_freq_hz,
    __grid_constant__ const float f_number,
    __grid_constant__ const float tukey_alpha,
    __grid_constant__ const float rx_start_s,
    __grid_constant__ const uint64_t n_output_voxels,
    __grid_constant__ const uint32_t receive_elements_batch_size
) {
    // Ensure DataType is one of the supported types for ultrasound beamforming
    static_assert(std::is_same_v<DataType, float> || std::is_same_v<DataType, float2>,
                  "DataType must be float (for RF data) or float2 (for I/Q data). "
                  "Other types like double/double2 or half/half2 would require kernel modifications.");
    constexpr bool is_complex = std::is_same_v<DataType, float2>;

    // Calculate the base voxel index for this block
    // threadIdx corresponds to: (x=frame_tid, y=voxel_tid)
    // blockIdx corresponds to: (x=voxel_batch, y=extra_voxel_batch (if overflow), z=receive_element_batch)
    // Each thread processes multiple frames and receive elements
    const unsigned int frame_tid = threadIdx.x;  // Frame dimension
    const unsigned int voxel_tid = threadIdx.y;  // Voxel dimension (within block)
    const unsigned int num_frame_threads = blockDim.x;
    const unsigned int num_voxels_per_block = blockDim.y;
    const uint32_t receive_element_block_start_idx = blockIdx.z * receive_elements_batch_size;
    const unsigned int receive_elements_in_batch = min(receive_elements_batch_size, n_receive_elements - receive_element_block_start_idx);
    // CUDA: blockIdx.x <= 2**16 - 1, blockIdx.y <= 2**16 - 1, gridDim.x <= 2**16 - 1
    // so we can use uint32_t for voxel_batch_idx
    const uint32_t voxel_batch_idx = blockIdx.x + blockIdx.y * gridDim.x;
    // However, voxel_batch_idx * num_voxels_per_block may overflow uint32_t, so we use uint64_t for voxel_idx
    const uint64_t voxel_idx = static_cast<uint64_t>(voxel_batch_idx) * num_voxels_per_block + voxel_tid;  // Voxel dimension (within block)

#ifdef CUDA_DEBUG
    const uint64_t n_channel_data = static_cast<uint64_t>(n_receive_elements) * static_cast<uint64_t>(n_samples) * static_cast<uint64_t>(n_frames);
    DEBUG_ASSERT(n_channel_data < UINT32_MAX);
#endif

    // Pre-calculate group variables for performance
    // Note: modulation_freq_hz is only used for I/Q data (float2), ignored for RF data (float)
    const float modulation_freq_rad = 2.0f * PI * modulation_freq_hz;

    // Dynamically allocated shared memory - organized as a single flat array
    // Indexing dimensions: [voxel_tid][receive_element_idx_in_batch]
    static __shared__ float2 voxel_tau_and_apod_weights[VOXELS_RECEIVE_ELEMENTS_BATCH_SIZE];

    // Skip if we're outside the valid voxel range
    if (voxel_idx >= n_output_voxels) return;

    // Load grid point and tx delay value for this voxel
    const float3 voxel_xyz = output_voxels_xyz[voxel_idx];
    const float voxel_tx_delay_s = tx_arrival_delays[voxel_idx];
    const float aperture_radius = voxel_xyz.z / (2.0f * f_number);
    const float aperture_radius_squared = aperture_radius * aperture_radius;

    // For the delay calculation phase, we use the frame-threads to parallelize over receive elements
    // Pre-compute delays and weights, which are shared across frames, but are different for each voxel
    for (unsigned int receive_element_idx_in_batch = frame_tid; receive_element_idx_in_batch < receive_elements_in_batch; receive_element_idx_in_batch += num_frame_threads) {
        const uint32_t receive_element_idx = receive_element_block_start_idx + receive_element_idx_in_batch;
        float3 rx_coord_m = rx_coords_m[receive_element_idx];

        float2 tau_and_weight = calculateTxRxDelayAndApodization<UseApodization>(
            rx_coord_m,
            voxel_xyz,
            aperture_radius_squared,
            aperture_radius,
            voxel_tx_delay_s,
            sampling_freq_hz,
            inv_sound_speed_m_s,
            tukey_alpha
        );

        const uint32_t shared_mem_idx = voxel_tid * receive_elements_in_batch + receive_element_idx_in_batch;
        DEBUG_ASSERT(shared_mem_idx < VOXELS_RECEIVE_ELEMENTS_BATCH_SIZE);  // Verify shared memory access is in bounds

        voxel_tau_and_apod_weights[shared_mem_idx] = tau_and_weight;

        DEBUG_ASSERT(receive_element_idx < n_receive_elements);  // Verify element index is valid
        DEBUG_ASSERT(receive_element_idx_in_batch < receive_elements_in_batch);  // Verify batch index is valid
    }
    __syncthreads();

    // Strided-loop over frames for coalesced memory access into channel_data
    for (uint32_t frame_idx = frame_tid; frame_idx < n_frames; frame_idx += num_frame_threads) {
        DataType frame_sum{};

        // Initialize frame_sum based on data type
        if constexpr (is_complex) {
            frame_sum = make_float2(0.0f, 0.0f);
        } else {
            frame_sum = 0.0f;
        }

        // Every thread (managing 1 voxel, for 1 frame per iteration)
        // Needs to sum over all receive elements in the batch
        for (uint32_t receive_element_idx_in_batch = 0; receive_element_idx_in_batch < receive_elements_in_batch; receive_element_idx_in_batch ++) {
            const uint32_t receive_element_idx = receive_element_block_start_idx + receive_element_idx_in_batch;
            const uint32_t shared_mem_idx = voxel_tid * receive_elements_in_batch + receive_element_idx_in_batch;
            const float2 tau_and_weight = voxel_tau_and_apod_weights[shared_mem_idx];
            const float physical_tau_s = tau_and_weight.x;    // Physical wave-travel time in seconds (for phase)
            const float apod_weight = tau_and_weight.y;       // Apodization weight

            // Skip if element is outside aperture (marked with physical_tau_s = -1.0f) or apodization weight is 0
            if ((physical_tau_s < 0.0f) || (apod_weight == 0.0f)) continue;

            // Receive-sample-index (float, before interpolation)
            const float sample_idx = (physical_tau_s - rx_start_s) * sampling_freq_hz;

            // Use template-based interpolation dispatch with unified bounds checking
            bool is_valid;
            DataType sensor_sample = interpolate_sample<DataType, interpType>(
                channel_data, sample_idx, receive_element_idx, frame_idx, n_samples, n_frames, is_valid
            );

            // Skip if sample is outside bounds
            if (!is_valid) continue;

            if constexpr (UseApodization) {
                sensor_sample *= apod_weight;
            }

            // Process and accumulate the sample data
            if constexpr (is_complex) {
                if (modulation_freq_hz != 0.0f) {
                    // Phase-shift I/Q data using physical wave-travel time (tau)
                    const float phi = modulation_freq_rad * physical_tau_s;
                    float cos_phi, sin_phi;
                    __sincosf(phi, &sin_phi, &cos_phi);
                    float shifted_sample_real = fmaf(sensor_sample.x, cos_phi, fmaf(sensor_sample.y, -sin_phi, 0.0f));
                    float shifted_sample_imag = fmaf(sensor_sample.y, cos_phi, fmaf(sensor_sample.x, sin_phi, 0.0f));
                    frame_sum += make_float2(shifted_sample_real, shifted_sample_imag);
                } else {
                    // Special case for modulation_freq_hz = 0
                    frame_sum += sensor_sample;
                }
            } else {
                // Real data - just accumulate (modulation_freq_hz is ignored for RF data)
                frame_sum += sensor_sample;
            }
        }
        const uint64_t beamformed_idx = static_cast<uint64_t>(voxel_idx) * static_cast<uint64_t>(n_frames) + static_cast<uint64_t>(frame_idx);
        DEBUG_ASSERT(beamformed_idx < static_cast<uint64_t>(n_output_voxels) * static_cast<uint64_t>(n_frames));  // Verify beamformed output index is valid

        // Use appropriate atomic add based on data type
        if constexpr (is_complex) {
            atomicAdd(&beamformed[beamformed_idx].x, frame_sum.x);
            atomicAdd(&beamformed[beamformed_idx].y, frame_sum.y);
        } else {
            atomicAdd(&beamformed[beamformed_idx], frame_sum);
        }
    }
}
