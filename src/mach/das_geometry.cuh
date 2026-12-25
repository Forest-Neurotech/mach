/**
 * @file das_geometry.cuh
 * @brief Delay-and-sum geometry: the delay and apodization weight of one receive element at one voxel.
 *
 * Device functions only. Nothing here reads channel data.
 */
#pragma once

#include <cmath>

#include <cuda_runtime.h>
#include <helper_math.h>

#ifndef PI
#define PI 3.14159265358979323846f
#endif

// Custom CUDA debug assertion macro that can be toggled on/off with:
// nvcc -D CUDA_DEBUG kernel.cu
// cccl also defines an assert.h header that we may want to use instead
#ifdef CUDA_DEBUG
    #define DEBUG_ASSERT(condition) assert(condition)
#else
    #define DEBUG_ASSERT(condition) ((void)0)
#endif

/**
 * @brief Tukey window apodization function
 *
 * @param r_norm: float, the normalized distance from the center of the aperture
 * @param alpha: float, the alpha parameter for the Tukey window
 *   - Range [0, 1]:
 *   - 0.0: no apodization (rectangular window)
 *   - 0.5: moderate apodization
 *   - 1.0: maximum apodization (Hann window)
 *
 * @remark: this is technically a half-window, because we only need
 * the positive half of the window for r_norm ∈ [0, 1].
 *
 * @remark: for more flexible apodization windows, we can pass in a
 * precomputed window array to the kernel, and use texture memory to
 * look up the apodization weight for each element.
 * https://github.com/Forest-Neurotech/mach/commit/580732cfe0f837b72b56f52d0ed035770546adfb
 */
static __device__ __forceinline__ float tukey_apod_weight(float r_norm, float alpha) {
    DEBUG_ASSERT(alpha >= 0.0f && alpha <= 1.0f);
    if ((r_norm < 0.0f) || (r_norm > 1.0f)) {
        return 0.0f;
    }
    if (r_norm <= (1.0f - alpha)) {
        // flat region
        return 1.0f;
    }
    // positive-taper region
    // use the mirror of the negative-taper region
    // https://en.wikipedia.org/wiki/Window_function#Tukey_window
    // r_norm_mirror corresponds to n/2 in the negative-taper region
    const float r_norm_mirror = 1.0f - r_norm;
    const float weight = 0.5f - 0.5f * cosf(PI * r_norm_mirror / alpha);
    return weight;
}

/**
 * @brief Calculate the transmit+receive delay and apodization weight for a single element position
 * @param rx_coord_m: float3, the position of the receive element (m)
 * @param voxel_xyz: float3, the position of the voxel (m)
 * @param aperture_radius_squared: float, the square of the aperture radius (m^2)
 * @param aperture_radius: float, the aperture radius (m)
 * @param voxel_tx_delay_s: float, the transmit delay time (seconds, includes rx_start_s offset)
 * @param sampling_freq_hz: float, the sampling frequency (Hz)
 * @param inv_sound_speed_m_s: float, the inverse of the speed of sound in medium (seconds/meters)
 * @param tukey_alpha: float, the alpha parameter for the Tukey window
 * @param rx_start_s: float, acquisition start time, i.e. how long after transmit was the first channel_data sample
*   (corresponds to t0 in biomecardio.com/publis/ultrasonics21.pdf)
 * @tparam UseApodization: bool, whether to use apodization
 * @return float2: (physical_tau_s, apod_weight)
 *         physical_tau_s: total physical wave-travel time in seconds (for phase correction)
 *              note: slightly different definition from biomecardio.com/publis/ultrasonics21.pdf
 *              here: tau = (d_TX + d_RX) / c, (does not include t0)
 *         apod_weight: apodization weight
 */
template<bool UseApodization>
__device__ static inline float2 calculateTxRxDelayAndApodization(
    const float3 rx_coord_m,
    const float3 voxel_xyz,
    const float aperture_radius_squared,
    const float aperture_radius,
    const float voxel_tx_delay_s,
    const float sampling_freq_hz,
    const float inv_sound_speed_m_s,
    float tukey_alpha
) {
    // Compute relative position and distance
    const float dx = rx_coord_m.x - voxel_xyz.x;
    const float dy = rx_coord_m.y - voxel_xyz.y;
    const float dz = rx_coord_m.z - voxel_xyz.z;
    const float horizontal_distance_squared = dx * dx + dy * dy;

    // Skip computation if outside aperture based on F-number (early out)
    if (horizontal_distance_squared > aperture_radius_squared) {
        return make_float2(-1.0f, 0.0f);  // Return invalid marker for elements outside aperture
    }

    // Calculate physical distances and wave-travel times
    const float rx_distance = __fsqrt_rn(horizontal_distance_squared + dz * dz);
    const float rx_delay_s = rx_distance * inv_sound_speed_m_s;  // rx_distance / speed_of_sound

    // For phase calculation: physical wave-travel time in seconds (tau = tx_time + rx_time)
    const float physical_tau_s = voxel_tx_delay_s + rx_delay_s;

    if constexpr (!UseApodization) {
        return make_float2(physical_tau_s, 1.0f);
    }

    // Calculate apodization weight
    const float horizontal_distance = __fsqrt_rn(horizontal_distance_squared); // Radial distance
    // Look up the apodization weight using the Tukey window function
    const float weight = tukey_apod_weight(horizontal_distance / aperture_radius, tukey_alpha);

    return make_float2(physical_tau_s, weight);
}
