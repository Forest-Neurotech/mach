/**
 * @file das_prepare.cuh
 * @brief The small kernels that run before the delay-and-sum kernel: measure the data's range, pack
 * the samples into half precision, and measure the scan grid.
 */
#pragma once

#include <cstdint>

#include <cuda_runtime.h>
#include <helper_math.h>

#include "das_layout.cuh"
#include "tensor_core.cuh"

/**
 * @brief Peak magnitude of the channel data.
 *
 * @param channel_data [n_values] components
 * @param[out] peak_bits Largest |component|, as float bits (positive floats order like unsigned
 *   integers, and NaN sorts above infinity). Must start at 0.
 */
__global__ void dataRangeKernel(const float* __restrict__ channel_data, const long long n_values,
                                unsigned* __restrict__ peak_bits) {
    constexpr int VALUES_PER_THREAD = 16;
    constexpr unsigned ABS_MASK = 0x7fffffffu;
    const long long first = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * VALUES_PER_THREAD;
    unsigned peak = 0u;
#pragma unroll
    for (int i = 0; i < VALUES_PER_THREAD; ++i) {
        if (first + i < n_values) peak = max(peak, __float_as_uint(channel_data[first + i]) & ABS_MASK);
    }
    peak = (unsigned)tc::lanes_max<tc::WARP_SIZE>((int)peak);  // nonnegative as int: same order
    if (threadIdx.x % tc::WARP_SIZE == 0 && peak > *peak_bits) atomicMax(peak_bits, peak);
}

/**
 * @brief Make the packed half-precision copy of the channel data (see "Packed samples").
 *
 * One thread per (element, frame block, sample) writes that sample's 8 frame slots.
 *
 * @param channel_data [n_receive_elements][n_samples][in_component_stride] components
 * @param[out] packed_high The copy, scaled by `scale` and rounded to half precision
 * @param[out] packed_low The rounding residuals, or nullptr
 * @param first_component, n_components The components of channel_data to pack: components 2f and
 *   2f + 1 become pair f. A last pair with one component gets zero for the other.
 * @param scale A power of two
 */
__global__ void packSamplesKernel(const float* __restrict__ channel_data, uint4* __restrict__ packed_high,
                                  uint4* __restrict__ packed_low, const int n_receive_elements, const int n_samples,
                                  const int n_samples_padded, const int in_component_stride, const int first_component,
                                  const int n_components, const int n_frames_padded, const float scale) {
    const int n_frame_blocks = n_frames_padded / SLOTS_PER_FRAME_BLOCK;
    const long long thread_idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_idx >= (long long)n_receive_elements * n_samples_padded * n_frame_blocks) return;
    const int frame_block = (int)(thread_idx % n_frame_blocks);
    const int sample_idx = (int)((thread_idx / n_frame_blocks) % n_samples_padded);
    const long long receive_element_idx = thread_idx / n_frame_blocks / n_samples_padded;

    const float* const sample_components =
        channel_data + (receive_element_idx * n_samples + sample_idx) * (long long)in_component_stride + first_component;
    uint32_t high[SLOTS_PER_FRAME_BLOCK], low[SLOTS_PER_FRAME_BLOCK];
#pragma unroll
    for (int i = 0; i < SLOTS_PER_FRAME_BLOCK; ++i) {
        const int slot = frame_block * SLOTS_PER_FRAME_BLOCK + i;
        const int group_first_frame = slot / tc::FRAMES_PER_GROUP * tc::FRAMES_PER_GROUP;
        const int frame_idx = group_first_frame + tc::frame_in_slot(slot % tc::FRAMES_PER_GROUP);
        float2 value = make_float2(0.0f, 0.0f);
        if (sample_idx < n_samples) {
            const int component0 = 2 * frame_idx, component1 = 2 * frame_idx + 1;
            if (component0 < n_components) value.x = sample_components[component0] * scale;
            if (component1 < n_components) value.y = sample_components[component1] * scale;
        }
        const tc::SplitHalf2 words = tc::split_half2(value);
        high[i] = words.high;
        low[i] = words.low;
    }
    const long long load_idx = receive_element_idx * packed_element_stride(n_samples_padded, n_frames_padded) +
                               (long long)frame_block * packed_frame_block_stride(n_samples_padded) +
                               (long long)sample_idx * LOADS_PER_SAMPLE;
    packed_high[load_idx] = make_uint4(high[0], high[1], high[2], high[3]);
    packed_high[load_idx + 1] = make_uint4(high[4], high[5], high[6], high[7]);
    if (packed_low) {
        packed_low[load_idx] = make_uint4(low[0], low[1], low[2], low[3]);
        packed_low[load_idx + 1] = make_uint4(low[4], low[5], low[6], low[7]);
    }
}

/**
 * @brief Length of the leading run of evenly stepped points: how the scan grid's axes are found.
 *
 * Looks at the points q[j] = scan_coords_m[j * stride], j < n_points. The run ends at the first step
 * that differs from the step before it by more than half that step's length, so a straight line or a
 * gentle arc is one run and the jump back to the start of the next line ends it.
 *
 * @param[out] run_length Index of the first point after the run. Must start at UINT_MAX, and stays
 *   there when all the points are one run.
 */
__global__ void gridRunLengthKernel(const float3* __restrict__ scan_coords_m, const long long stride,
                                    const long long n_points, unsigned* __restrict__ run_length) {
    const long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (j >= n_points - 1) return;
    const float3 previous_step = scan_coords_m[j * stride] - scan_coords_m[(j - 1) * stride];
    const float3 next_step = scan_coords_m[(j + 1) * stride] - scan_coords_m[j * stride];
    const float3 change = next_step - previous_step;
    if (dot(change, change) > 0.25f * dot(previous_step, previous_step)) atomicMin(run_length, (unsigned)(j + 1));
}

/**
 * @brief Largest change in delay, in samples, between neighbours along each axis of the scan grid.
 *
 * An upper bound for any receive element: the change in transmit arrival plus the distance between
 * the two points (the most a receive path can change).
 *
 * @param n0, n1, n2 Grid shape; point (i0, i1, i2) is scan point (i0 * n1 + i1) * n2 + i2
 * @param[out] max_step_bits [3] The largest step along each axis, as float bits. Must start at 0.
 */
__global__ void gridDelayStepKernel(const float3* __restrict__ scan_coords_m, const float* __restrict__ tx_arrivals_s,
                                    const int n0, const int n1, const int n2, const float sampling_freq_hz,
                                    const float inv_sound_speed_m_s, unsigned* __restrict__ max_step_bits) {
    const long long scan_idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (scan_idx >= (long long)n0 * n1 * n2) return;
    const int i2 = (int)(scan_idx % n2), i1 = (int)((scan_idx / n2) % n1), i0 = (int)(scan_idx / ((long long)n1 * n2));
    const long long strides[3] = {(long long)n1 * n2, (long long)n2, 1LL};
    const bool has_next[3] = {i0 + 1 < n0, i1 + 1 < n1, i2 + 1 < n2};
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        if (!has_next[axis]) continue;
        const long long next_idx = scan_idx + strides[axis];
        const float tx_change_s = fabsf(tx_arrivals_s[next_idx] - tx_arrivals_s[scan_idx]);
        const float rx_change_s = length(scan_coords_m[next_idx] - scan_coords_m[scan_idx]) * inv_sound_speed_m_s;
        const float step_samples = sampling_freq_hz * (tx_change_s + rx_change_s);
        const unsigned bits = __float_as_uint(step_samples);
        if (step_samples == step_samples && bits > max_step_bits[axis]) atomicMax(&max_step_bits[axis], bits);
    }
}
