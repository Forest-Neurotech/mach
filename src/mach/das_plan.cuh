/**
 * @file das_plan.cuh
 * @brief Host side of a beamform call on device arrays: check sizes, choose the block and grid
 * dimensions, and launch beamformKernel.
 */
#pragma once

#include <climits>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <helper_cuda.h>

#include "das_kernel.cuh"

/**
 * @brief Beamforming function template wrapper that calls the appropriate kernel based on the data type.
 *
 * This function sets up the CUDA environment and calls the beamformKernel to perform delay-and-sum beamforming.
 * It handles both float (RF data) and float2 (I/Q data) variants.

 * The implementation uses CUDA with:
 * - One block processes multiple output voxels
 * - Thread dimensions: (frames, voxels)
 * - Shared memory for delay and apodization tables
 * - Coalesced memory access patterns
 *
 * @tparam DataType Either float (for RF data) or float2 (for I/Q data)
 * @param d_channel_data Device pointer to sensor data [n_receive_elements, n_samples, n_frames]
 * @param d_rx_coords_m Device pointer to receive element positions [n_receive_elements, 3]
 * @param d_scan_coords_m Device pointer to output voxel positions [n_output_voxels, 3]
 * @param d_tx_arrivals_s Device pointer to transmit delays [n_output_voxels]
 * @param d_out Device pointer to output beamformed data [n_output_voxels, n_frames]
 * @param n_receive_elements Number of receive elements
 * @param n_samples Number of time samples
 * @param n_output_voxels Number of output voxels
 * @param n_frames Number of frames to beamform
 * @param f_number F-number for aperture growth control
 * @param rx_start_s Receive start time offset (seconds, corresponds to t0 in biomecardio.com/publis/ultrasonics21.pdf)
 * @param sampling_freq_hz Sampling frequency of channel_data (Hz)
 * @param sound_speed_m_s Speed of sound in medium (meters/second)
 * @param modulation_freq_hz Modulation frequency (Hz)
 * @param tukey_alpha Tukey window alpha for apodization (0=no apodization, 1=full apodization)
 * @param interp_type Interpolation method for sensor data sampling
 * @param stream CUDA stream to launch on. The kernel runs asynchronously on this stream.
 */
template<typename DataType>
void _beamform_impl(
    const DataType* d_channel_data,
    const float3* d_rx_coords_m,
    const float3* d_scan_coords_m,
    const float* d_tx_arrivals_s,
    DataType* d_out,
    uint32_t n_receive_elements,
    uint32_t n_samples,
    uint64_t n_output_voxels,
    uint32_t n_frames,
    float f_number,
    float rx_start_s,
    float sampling_freq_hz,
    float sound_speed_m_s,
    float modulation_freq_hz,
    float tukey_alpha,
    InterpolationType interp_type,
    cudaStream_t stream
) {
    // Check for potential overflow in sensor data indexing
    const uint64_t n_channel_data = static_cast<uint64_t>(n_receive_elements) * static_cast<uint64_t>(n_samples) * static_cast<uint64_t>(n_frames);
    if (n_channel_data > UINT32_MAX) {
        throw std::runtime_error("Error: Sensor data array size exceeds 32-bit indexing limit. Maximum size is " +
                                std::to_string(UINT32_MAX) + " elements, but requested size is " +
                                std::to_string(n_channel_data) + " elements.");
    }

    if (tukey_alpha < 0.0f || tukey_alpha > 1.0f) {
        throw std::runtime_error("Error: tukey_alpha must be in range [0, 1], but got " +
                                std::to_string(tukey_alpha));
    }
    bool apod_flag = tukey_alpha > 0.0f;
    const float inv_sound_speed_m_s = 1.0f / sound_speed_m_s;

    // Calculate block dimensions
    const int frames_per_block = min(n_frames, MAX_FRAME_THREADS_PER_BLOCK);
    const int voxels_per_block = calculate_voxels_per_block(frames_per_block);
    dim3 threads_per_block(frames_per_block, voxels_per_block);
    DEBUG_ASSERT(threads_per_block.x * threads_per_block.y <= 1024); // CUDA thread-count limit per block

    const int receive_elements_batch_size = calculate_receive_elements_batch_size(voxels_per_block);

#ifdef CUDA_DEBUG
    std::cout << "Thread dimensions: " << threads_per_block.x << " (frames) x " << threads_per_block.y
              << " (voxels) = " << threads_per_block.x * threads_per_block.y << " threads per block" << std::endl;
#endif

    // Calculate grid dimension - each block processes voxels_per_block voxels
    if (n_output_voxels > INT_MAX) {
        throw std::runtime_error("Error: Number of voxels (" + std::to_string(n_output_voxels) +
                                 ") exceeds the maximum integer value (" + std::to_string(INT_MAX) + ").");
    }
    const int num_blocks = (n_output_voxels + voxels_per_block - 1) / voxels_per_block;
    const int max_blocks_per_dim = (1 << 16) - 32; // 2**16 - 32 is the max, CUDA recommends multiples of 32

    // Calculate grid dimensions ensuring x dimension doesn't exceed max_blocks_per_dim
    // x&y dimensions: voxel-batches, z dimension: receive-element-batches
    const int grid_x = min(max_blocks_per_dim, num_blocks);
    const int grid_y = (num_blocks + grid_x - 1) / grid_x;
    const int grid_z = (n_receive_elements + receive_elements_batch_size - 1) / receive_elements_batch_size;
    dim3 grid(grid_x, grid_y, grid_z);

    // Check if our shared memory allocation will fit
    static constexpr int shared_mem_size = VOXELS_RECEIVE_ELEMENTS_BATCH_SIZE * sizeof(float2);
    int device_id;
    checkCudaErrors(cudaGetDevice(&device_id));
    int max_shared_mem;
    checkCudaErrors(cudaDeviceGetAttribute(&max_shared_mem, cudaDevAttrMaxSharedMemoryPerBlock, device_id));

    if (shared_mem_size > max_shared_mem) {
        throw std::runtime_error("Error: Shared memory per block (" + std::to_string(shared_mem_size)
                  + " bytes) exceeds device limit (" + std::to_string(max_shared_mem)
                  + " bytes). Reducing DEFAULT_NUM_VOXELS_PER_BLOCK or DEFAULT_RECEIVE_ELEMENTS_BATCH_SIZE is required.");
    }

    // Process all voxels with the kernel
    // We use template compile-time specialization to handle the different cases
    // Dispatch based on apodization and interpolation type
    if (apod_flag) {
        if (interp_type == InterpolationType::NearestNeighbor) {
            checkCudaErrors(cudaFuncSetCacheConfig(beamformKernel<DataType, true, InterpolationType::NearestNeighbor>, CACHE_CONFIG));
            beamformKernel<DataType, true, InterpolationType::NearestNeighbor><<<grid, threads_per_block, 0, stream>>>(
                d_channel_data, n_frames, n_receive_elements, n_samples,
                d_rx_coords_m, d_scan_coords_m, d_tx_arrivals_s, d_out,
                sampling_freq_hz, inv_sound_speed_m_s, modulation_freq_hz,
                f_number, tukey_alpha, rx_start_s, n_output_voxels, receive_elements_batch_size
            );
        } else { // Linear interpolation
            checkCudaErrors(cudaFuncSetCacheConfig(beamformKernel<DataType, true, InterpolationType::Linear>, CACHE_CONFIG));
            beamformKernel<DataType, true, InterpolationType::Linear><<<grid, threads_per_block, 0, stream>>>(
                d_channel_data, n_frames, n_receive_elements, n_samples,
                d_rx_coords_m, d_scan_coords_m, d_tx_arrivals_s, d_out,
                sampling_freq_hz, inv_sound_speed_m_s, modulation_freq_hz,
                f_number, tukey_alpha, rx_start_s, n_output_voxels, receive_elements_batch_size
            );
        }
    } else {
        if (interp_type == InterpolationType::NearestNeighbor) {
            checkCudaErrors(cudaFuncSetCacheConfig(beamformKernel<DataType, false, InterpolationType::NearestNeighbor>, CACHE_CONFIG));
            beamformKernel<DataType, false, InterpolationType::NearestNeighbor><<<grid, threads_per_block, 0, stream>>>(
                d_channel_data, n_frames, n_receive_elements, n_samples,
                d_rx_coords_m, d_scan_coords_m, d_tx_arrivals_s, d_out,
                sampling_freq_hz, inv_sound_speed_m_s, modulation_freq_hz,
                f_number, tukey_alpha, rx_start_s, n_output_voxels, receive_elements_batch_size
            );
        } else { // Linear interpolation
            checkCudaErrors(cudaFuncSetCacheConfig(beamformKernel<DataType, false, InterpolationType::Linear>, CACHE_CONFIG));
            beamformKernel<DataType, false, InterpolationType::Linear><<<grid, threads_per_block, 0, stream>>>(
                d_channel_data, n_frames, n_receive_elements, n_samples,
                d_rx_coords_m, d_scan_coords_m, d_tx_arrivals_s, d_out,
                sampling_freq_hz, inv_sound_speed_m_s, modulation_freq_hz,
                f_number, tukey_alpha, rx_start_s, n_output_voxels, receive_elements_batch_size
            );
        }
    }
    // Report launch errors without waiting for the kernel to finish.
    checkCudaErrors(cudaGetLastError());
}
