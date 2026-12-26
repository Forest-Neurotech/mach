/**
 * @file das_kernel.cuh
 * @brief The delay-and-sum kernel, on tensor cores.
 *
 * mach's one beamforming kernel: complex I/Q or real RF data, nearest or linear interpolation.
 *
 * The sum  out[point, frame] = sum over elements of  w0 * x[element, i, frame] + w1 * x[element, i + 1, frame]
 * has complex weights (interpolation x apodization x phase rotation) that are the same for every
 * frame, so it is a matrix product per element: [points x samples] weights times [samples x frames]
 * data. Tensor cores multiply half-precision matrices far faster than CUDA cores multiply floats;
 * tensor_core.cuh describes the instruction and how points, samples and frames map onto it.
 *
 * Components and pairs:
 *   - the channel data and the output are arrays of float components, and the kernel beamforms them
 *     two at a time. Each multiply applies a 2 x 2 weight block to a pair of components;
 *   - real RF data are the plain case: a component is a frame, and a pair is two consecutive frames.
 *     The weight block is diagonal (interpolation x apodization on both), so the two frames of a
 *     pair never mix. An odd frame count leaves the last pair with one component;
 *   - I/Q data are the case that needs the pair: its components are a frame's real and imaginary
 *     part, and with a modulation frequency the weight block is a rotation that mixes them. Without
 *     one it is diagonal, exactly as for RF.
 * The code below calls a pair of components a frame, as that is what it is for I/Q data.
 *
 * Precision:
 *   - weights are computed in FP32, then split into a half-precision value plus its rounding
 *     residual, and both are multiplied; products are accumulated across elements in FP32;
 *   - the channel data are scaled by a power of two so their peak is near 2^10, and rounded to half
 *     precision (11 significant bits). Integer data of up to 12 bits are exact; other data carry a
 *     relative error of about 1e-4;
 *   - with SplitData (precision "fp32") the data's rounding residuals are multiplied too, at the
 *     cost of a third multiply per element pair and a second packed copy. Error about 1e-6.
 *
 * Generality:
 *   - any frame count: frames are padded with zeros up to a whole block, at most one block more.
 *     Padding costs nothing in units of 8 frames: those are neither read nor multiplied;
 *   - any sampling rate and grid: a tile's 8 points usually read each element within one window of 8
 *     consecutive samples. When they span more, the block makes one pass per window;
 *   - any point order: the host finds the scan grid's axes from the coordinates and lays tiles along
 *     the axis where the delay changes least. Points that form no grid are still beamformed
 *     correctly, as one long line (more windows, so slower).
 */
#pragma once

#include <cstdint>

#include <cuda_runtime.h>
#include <helper_math.h>

#include "das_geometry.cuh"
#include "das_layout.cuh"
#include "tensor_core.cuh"

// ---- Per-point weights ----------------------------------------------------------------------------

/** A scan point as a block keeps it in shared memory. */
struct BlockPoint {
    float3 position_m;
    float tx_arrival_s;
    float aperture_radius_squared;  ///< negative: no such point (past the end of the grid)
};

/** What one receive element contributes to one scan point: up to two samples, each with a complex weight. */
struct PointTaps {
    int n_taps;           ///< 0 (nothing: outside the aperture or the record), 1 or 2
    int first_sample;     ///< the second tap, if any, is the next sample
    float2 weight_first;
    float2 weight_second;
};

/**
 * @brief Samples and complex weights with which `rx_coord_m` contributes to `point`.
 *
 * The weight is interpolation x apodization x phase rotation; it is real when there is no modulation.
 */
template<bool UseApodization>
__device__ __forceinline__ PointTaps compute_point_taps(const float3 rx_coord_m, const BlockPoint& point, const DasParams& p) {
    PointTaps taps;
    taps.n_taps = 0;
    taps.first_sample = 0;
    taps.weight_first = make_float2(0.0f, 0.0f);
    taps.weight_second = make_float2(0.0f, 0.0f);

    const float aperture_radius = point.position_m.z / (2.0f * p.f_number);
    const float2 tau_and_weight = calculateTxRxDelayAndApodization<UseApodization>(
        rx_coord_m, point.position_m, point.aperture_radius_squared, aperture_radius, point.tx_arrival_s,
        p.sampling_freq_hz, p.inv_sound_speed_m_s, p.tukey_alpha);
    const float physical_tau_s = tau_and_weight.x;
    const float apod_weight = tau_and_weight.y;
    if ((physical_tau_s < 0.0f) || (apod_weight == 0.0f)) return taps;

    const float sample_idx = (physical_tau_s - p.rx_start_s) * p.sampling_freq_hz;
    float lerp_alpha = 0.0f;
    if (p.nearest) {
        unsigned int sample_idx_round;
        if (!nearest_sample_index(sample_idx, p.n_samples, sample_idx_round)) return taps;
        taps.first_sample = (int)sample_idx_round;
        taps.n_taps = 1;
    } else {
        LinearTaps linear;
        if (!linear_sample_taps(sample_idx, p.n_samples, linear)) return taps;
        taps.first_sample = (int)linear.sample_idx_floor;
        taps.n_taps = (linear.sample_idx_ceil != linear.sample_idx_floor) ? 2 : 1;
        lerp_alpha = linear.lerp_alpha;
    }

    // Phase rotation exp(j 2 pi f_mod tau)
    float sin_phi = 0.0f, cos_phi = 1.0f;
    if (p.modulation_freq_rad != 0.0f) __sincosf(p.modulation_freq_rad * physical_tau_s, &sin_phi, &cos_phi);
    const float weight_floor = 1.0f - lerp_alpha;
    taps.weight_first = make_float2(weight_floor * cos_phi * apod_weight, weight_floor * sin_phi * apod_weight);
    taps.weight_second = make_float2(lerp_alpha * cos_phi * apod_weight, lerp_alpha * sin_phi * apod_weight);
    return taps;
}

/// A-operand words of one tap: the weight as half2, and its half-precision residual.
constexpr int WORDS_PER_TAP = 2;
constexpr int WORDS_PER_POINT = 2 * WORDS_PER_TAP;

/** What one point reads from one window of one element. */
struct WindowWeights {
    uint32_t words[WORDS_PER_POINT];  ///< [first tap: high, low; second tap: high, low]; zero for a tap outside the window
    uint16_t tap_map;                 ///< where the taps are in the window (see tc::add_tap)
    bool any;                         ///< whether a tap fell in this window
};

/**
 * @brief The part of a point's taps that falls in window `window` of its element.
 * @param element_first_sample Earliest sample any point of the block reads from this element
 * @param window Which window of 8 samples, counted from element_first_sample
 * @param window_start First sample of that window in the packed copy
 */
__device__ __forceinline__ WindowWeights window_weights(const PointTaps& taps, int element_first_sample, int window, int window_start) {
    WindowWeights row;
#pragma unroll
    for (int i = 0; i < WORDS_PER_POINT; ++i) row.words[i] = 0u;
    row.tap_map = tc::TAP_MAP_EMPTY;
    row.any = false;
    // The real output row multiplies (x_re, x_im) by (w_re, -w_im); see tc::imaginary_row for the other.
    if (taps.n_taps >= 1 && (taps.first_sample - element_first_sample) / tc::SAMPLES_PER_WINDOW == window) {
        const tc::SplitHalf2 split = tc::split_half2(make_float2(taps.weight_first.x, -taps.weight_first.y));
        row.words[0] = split.high;
        row.words[1] = split.low;
        row.tap_map = tc::add_tap(row.tap_map, taps.first_sample - window_start, tc::FIRST_TAP);
        row.any = true;
    }
    if (taps.n_taps == 2 && (taps.first_sample + 1 - element_first_sample) / tc::SAMPLES_PER_WINDOW == window) {
        const tc::SplitHalf2 split = tc::split_half2(make_float2(taps.weight_second.x, -taps.weight_second.y));
        row.words[2] = split.high;
        row.words[3] = split.low;
        row.tap_map = tc::add_tap(row.tap_map, taps.first_sample + 1 - window_start, tc::SECOND_TAP);
        row.any = true;
    }
    return row;
}

// ---- Block-shared tables --------------------------------------------------------------------------

/// Receive elements considered per batch: each lane of a warp tests one against the block's aperture.
constexpr int CANDIDATES_PER_BATCH = tc::WARP_SIZE;
/** What one tile reads from one window of one candidate element: a row of the block's weight table. */
struct WeightRow {
    uint32_t words[tc::POINTS_PER_TILE][WORDS_PER_POINT];
    uint16_t tap_map[tc::POINTS_PER_TILE];
    int sample_offset;  ///< where the candidate's window starts in the packed samples (in its first tile's row)
};
// The candidates write their rows at the same time: an odd number of words per row spreads those
// writes over different shared-memory banks.
static_assert(sizeof(WeightRow) % 8 == 4, "a WeightRow must be an odd number of 4-byte words");

/** Shared memory of one block of beamformKernel. */
template<int TilesPerBlock>
struct BlockTables {
    // The table decides how many blocks fit on a multiprocessor at once (see Tiling::min_blocks_per_sm),
    // so a row holds only the two taps each point has, not the A operand's four sparsity groups.
    WeightRow weights[CANDIDATES_PER_BATCH * TilesPerBlock];  ///< [candidate][tile]
    // The next two are rebuilt by every pass. Each has two slots used alternately, so that thread 0
    // can clear the next pass's slot while the other threads still read this pass's.
    unsigned has_weights[2];                  ///< bit per candidate: some point has a tap in this window
    int n_windows[2];                         ///< most windows any candidate of the batch needs (0: one)
    BlockPoint points[TilesPerBlock * tc::POINTS_PER_TILE];
};

/** The (x, y) bounding box and largest receive aperture of a block's points. */
struct BlockBounds {
    float x_min, x_max, y_min, y_max;
    float aperture_radius_squared_max;  ///< negative: the block has no points
};

/** @brief Bounds of the block's points; every lane of the warp gets the same answer. */
template<int TilesPerBlock>
__device__ __forceinline__ BlockBounds block_bounds(const BlockTables<TilesPerBlock>& tables, int lane) {
    BlockBounds bounds{3.0e38f, -3.0e38f, 3.0e38f, -3.0e38f, -1.0f};
    for (int i = lane; i < TilesPerBlock * tc::POINTS_PER_TILE; i += tc::WARP_SIZE) {
        const BlockPoint& point = tables.points[i];
        if (point.aperture_radius_squared >= 0.0f) {
            bounds.x_min = fminf(bounds.x_min, point.position_m.x);
            bounds.x_max = fmaxf(bounds.x_max, point.position_m.x);
            bounds.y_min = fminf(bounds.y_min, point.position_m.y);
            bounds.y_max = fmaxf(bounds.y_max, point.position_m.y);
            bounds.aperture_radius_squared_max = fmaxf(bounds.aperture_radius_squared_max, point.aperture_radius_squared);
        }
    }
    bounds.x_min = tc::lanes_min<tc::WARP_SIZE>(bounds.x_min);
    bounds.x_max = tc::lanes_max<tc::WARP_SIZE>(bounds.x_max);
    bounds.y_min = tc::lanes_min<tc::WARP_SIZE>(bounds.y_min);
    bounds.y_max = tc::lanes_max<tc::WARP_SIZE>(bounds.y_max);
    bounds.aperture_radius_squared_max = tc::lanes_max<tc::WARP_SIZE>(bounds.aperture_radius_squared_max);
    return bounds;
}

/**
 * @brief Whether an element is within the receive aperture of any point in the box.
 *
 * A superset test (hence the small margin): compute_point_taps applies the exact per-point test.
 */
__device__ __forceinline__ bool element_may_contribute(const float3 rx_coord_m, const BlockBounds& bounds) {
    const float dx = fmaxf(fmaxf(bounds.x_min - rx_coord_m.x, rx_coord_m.x - bounds.x_max), 0.0f);
    const float dy = fmaxf(fmaxf(bounds.y_min - rx_coord_m.y, rx_coord_m.y - bounds.y_max), 0.0f);
    // Rounding must never exclude an element that the exact test would accept
    constexpr float RELATIVE_MARGIN = 1.0001f;
    constexpr float ABSOLUTE_MARGIN_M2 = 1e-12f;
    return (dx * dx + dy * dy) <= bounds.aperture_radius_squared_max * RELATIVE_MARGIN + ABSOLUTE_MARGIN_M2;
}

/** Two candidate elements (indices into the batch's tables) that share one MMA. */
struct CandidatePair {
    int first;
    int second;       ///< equal to first when there is no second
    bool has_second;
};

/** @brief Take the next one or two candidates out of `pending` (a bit per candidate; must be nonzero). */
__device__ __forceinline__ CandidatePair pop_pair(unsigned& pending) {
    CandidatePair pair;
    pair.first = __ffs(pending) - 1;
    pending &= pending - 1;
    pair.has_second = pending != 0u;
    pair.second = pair.has_second ? __ffs(pending) - 1 : pair.first;
    if (pair.has_second) pending &= pending - 1;
    return pair;
}

// ---- The kernel -----------------------------------------------------------------------------------

/**
 * @brief Tensor-core delay-and-sum for I/Q or RF data, as pairs of components (see "Components and pairs").
 *
 * Thread organization:
 * - Grid: (x = position in the scan grid, y = block of Tiling::frames_per_block frames)
 * - Block: Tiling::warps_per_block warps. Every warp works on all of the block's tiles
 *   (8 scan points each) and owns Tiling::frames_per_warp of the block's frames.
 *
 * A block walks the receive elements 32 at a time:
 *   1. Aperture test: one element per lane against the bounding box of the block's points.
 *      Elements out of reach of every point are dropped.
 *   2. Weight phase (whole block, shared by all frames): for each remaining element and each tile,
 *      one thread computes the 8 points' taps and writes them to the weight table in shared memory.
 *   3. Multiply phase (each warp, for its frames): elements are taken two at a time; the warp loads
 *      their samples once and, per tile, each lane takes its A-operand words from the table and the
 *      warp runs one MMA per 8 frames.
 * Steps 2 and 3 repeat once per window of 8 samples when the block's points read an element over
 * more than one window (steep delays); usually that is once.
 *
 * The results are added to `beamformed` at the end, so several passes can accumulate into it.
 *
 * @tparam Tiling A BlockTiling
 * @tparam UseApodization Whether to apply Tukey window apodization
 * @tparam SplitData Whether to also multiply the half-precision residual of the channel data
 */
template<typename Tiling, bool UseApodization, bool SplitData>
__global__ void __launch_bounds__(Tiling::threads_per_block, Tiling::min_blocks_per_sm) beamformKernel(__grid_constant__ const DasParams p) {
    constexpr int TILES = Tiling::tiles_per_block;
    constexpr int FRAME_GROUPS = Tiling::frame_groups_per_warp;
    constexpr int BLOCK_POINTS = TILES * tc::POINTS_PER_TILE;
    static_assert(TILES >= 1 && TILES <= tc::WARP_SIZE && (TILES & (TILES - 1)) == 0,
                  "tiles per block must be a power of two: a candidate's lanes are reduced with warp shuffles");

    extern __shared__ __align__(16) unsigned char shared_memory[];
    BlockTables<TILES>& tables = *reinterpret_cast<BlockTables<TILES>*>(shared_memory);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int thread = warp * tc::WARP_SIZE + lane;
    // In the multiply phase a lane holds one point's row of each tile, and a quarter of the columns
    const int row = tc::fragment_row(lane);
    const int quad = tc::fragment_quad(lane);
    // In the weight phase a thread computes one tile's weights for one candidate element
    const int candidate = thread / TILES;
    const int weight_tile = thread % TILES;
    const bool leads_candidate = weight_tile == 0;

    // ---- The block's points ----------------------------------------------------------------------
    const BlockPosition block = block_position((int)blockIdx.x, p.axes, TILES);
    if (thread < 2) {
        tables.has_weights[thread] = 0u;
        tables.n_windows[thread] = 0;
    }
    if (thread < BLOCK_POINTS) {
        BlockPoint point{make_float3(0.0f, 0.0f, 0.0f), 0.0f, -1.0f};
        const long long scan_idx = block_point_index(p.axes, block, thread / tc::POINTS_PER_TILE, thread % tc::POINTS_PER_TILE);
        if (scan_idx >= 0) {
            point.position_m = p.scan_coords_m[scan_idx];
            point.tx_arrival_s = p.tx_arrivals_s[scan_idx];
            const float aperture_radius = point.position_m.z / (2.0f * p.f_number);
            point.aperture_radius_squared = aperture_radius * aperture_radius;
        }
        tables.points[thread] = point;
    }
    __syncthreads();
    const BlockBounds bounds = block_bounds(tables, lane);
    if (bounds.aperture_radius_squared_max < 0.0f) return;  // no points: the same for every thread

    // ---- This warp's frames ----------------------------------------------------------------------
    const int first_frame = blockIdx.y * Tiling::frames_per_block + warp * Tiling::frames_per_warp;
    // A warp past the last frame multiplies nothing, but still helps with the weight phase
    const bool warp_has_frames = first_frame < p.n_frames;

    // sums[tile][frame group][mma] = this lane's four MMA outputs: (component 0, component 1) x two pairs
    float sums[TILES][FRAME_GROUPS][tc::MMAS_PER_FRAME_GROUP][4];
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile)
#pragma unroll
        for (int group = 0; group < FRAME_GROUPS; ++group)
#pragma unroll
            for (int mma = 0; mma < tc::MMAS_PER_FRAME_GROUP; ++mma)
#pragma unroll
                for (int i = 0; i < 4; ++i) sums[tile][group][mma][i] = 0.0f;

    // Where this lane reads the packed samples. Its B fragment is column `row` of each MMA, which is
    // word `row` of the MMA's frame block. Of each element's window it holds the samples at K
    // positions `quad` and `4 + quad`.
    const long long frame_block_words = (long long)packed_frame_block_stride(p.n_samples_padded) * SLOTS_PER_LOAD;
    const int element_stride = (int)packed_element_stride(p.n_samples_padded, p.n_frames_padded);  // host checks it fits
    const long long lane_offset = (first_frame / tc::FRAMES_PER_MMA) * frame_block_words + row;
    const uint32_t* const lane_samples_high = reinterpret_cast<const uint32_t*>(p.samples_high) + lane_offset;
    const uint32_t* const lane_samples_low = reinterpret_cast<const uint32_t*>(p.samples_low) + lane_offset;
    const int lower_sample_offset = tc::window_offset_at(quad) * tc::FRAMES_PER_MMA;
    const int upper_sample_offset = tc::window_offset_at(tc::GROUPS_PER_WINDOW + quad) * tc::FRAMES_PER_MMA;
    // Frame blocks past the last frame are padding, and neither read nor multiplied. They come last,
    // so a group stops at its first one. A group's first block is not tested: the test would cost
    // full blocks 4%, and only the unused groups of a call's last warp are spared by it.
    auto is_padding = [&](int group, int mma) {
        return mma > 0 && first_frame + (group * tc::MMAS_PER_FRAME_GROUP + mma) * tc::FRAMES_PER_MMA >= p.n_frames;
    };

    /** This lane's samples of an element pair: [frame group][mma][first: lower, upper; second: lower, upper]. */
    auto load_pair_samples = [&](uint32_t (&samples)[FRAME_GROUPS][tc::MMAS_PER_FRAME_GROUP][4], const uint32_t* lane_samples,
                                 const CandidatePair& pair) {
        const uint32_t* const first = lane_samples + (long long)tables.weights[pair.first * TILES].sample_offset * SLOTS_PER_LOAD;
        const uint32_t* const second = lane_samples + (long long)tables.weights[pair.second * TILES].sample_offset * SLOTS_PER_LOAD;
#pragma unroll
        for (int group = 0; group < FRAME_GROUPS; ++group) {
#pragma unroll
            for (int mma = 0; mma < tc::MMAS_PER_FRAME_GROUP; ++mma) {
                if (is_padding(group, mma)) break;
                const long long block_offset = (group * tc::MMAS_PER_FRAME_GROUP + mma) * frame_block_words;
                samples[group][mma][0] = __ldg(first + block_offset + lower_sample_offset);
                samples[group][mma][1] = __ldg(first + block_offset + upper_sample_offset);
                samples[group][mma][2] = __ldg(second + block_offset + lower_sample_offset);
                samples[group][mma][3] = __ldg(second + block_offset + upper_sample_offset);
            }
        }
    };

    /** This lane's A-operand words of one element: point `row`'s tap in sparsity group `quad`, if it has one there. */
    auto lane_weights = [&](const WeightRow& table_row, bool has_element, uint32_t& high, uint32_t& low, uint32_t& metadata) {
        const uint32_t tap_map = table_row.tap_map[row];
        const uint32_t tap = tc::tap_in_group(tap_map, quad);
        const bool has_tap = has_element && tap != tc::NO_TAP;
        const uint32_t* const tap_words = table_row.words[row] + (tap == tc::SECOND_TAP ? WORDS_PER_TAP : 0);
        high = has_tap ? tap_words[0] : 0u;
        low = has_tap ? tap_words[1] : 0u;
        metadata = tc::window_metadata(tap_map);
    };

    /** Multiply an element pair's weights with its samples, for every tile and all of this warp's frames. */
    auto multiply_pair = [&](const uint32_t (&samples_high)[FRAME_GROUPS][tc::MMAS_PER_FRAME_GROUP][4],
                             const uint32_t (&samples_low)[FRAME_GROUPS][tc::MMAS_PER_FRAME_GROUP][4], const CandidatePair& pair) {
#pragma unroll
        for (int tile = 0; tile < TILES; ++tile) {
            tc::MmaWeights weights_high, weights_low;
            uint32_t metadata_first, metadata_second;
            lane_weights(tables.weights[pair.first * TILES + tile], true, weights_high.a[0], weights_low.a[0], metadata_first);
            lane_weights(tables.weights[pair.second * TILES + tile], pair.has_second, weights_high.a[2], weights_low.a[2],
                         metadata_second);
            weights_high.a[1] = tc::imaginary_row(weights_high.a[0]);
            weights_high.a[3] = tc::imaginary_row(weights_high.a[2]);
            weights_low.a[1] = tc::imaginary_row(weights_low.a[0]);
            weights_low.a[3] = tc::imaginary_row(weights_low.a[2]);
            // Even quads carry the metadata of the first element's window, odd quads the second's
            weights_high.metadata = tc::mma_metadata((quad & 1) ? metadata_second : metadata_first);
            weights_low.metadata = weights_high.metadata;
#pragma unroll
            for (int group = 0; group < FRAME_GROUPS; ++group) {
#pragma unroll
                for (int mma = 0; mma < tc::MMAS_PER_FRAME_GROUP; ++mma) {
                    if (is_padding(group, mma)) break;
                    const uint32_t b0 = samples_high[group][mma][0], b1 = samples_high[group][mma][1];
                    const uint32_t b2 = samples_high[group][mma][2], b3 = samples_high[group][mma][3];
                    // The tensor core's own FP32 accumulate truncates on every add, which over
                    // thousands of elements leaves a ~1e-4 relative bias. So each pair's products
                    // start from zero (smallest terms first) and are added to `sums` with IEEE rounding.
                    float products[4];
                    tc::mma_sparse(products, weights_low, b0, b1, b2, b3);  // weight residual x data
                    if constexpr (SplitData) {
                        tc::mma_sparse_add(products, weights_high,           // weight x data residual
                                           samples_low[group][mma][0], samples_low[group][mma][1],
                                           samples_low[group][mma][2], samples_low[group][mma][3]);
                    }
                    tc::mma_sparse_add(products, weights_high, b0, b1, b2, b3);  // weight x data
#pragma unroll
                    for (int i = 0; i < 4; ++i) sums[tile][group][mma][i] += products[i];
                }
            }
        }
    };

    int mask_slot = 0;     // which slot of tables.has_weights the current pass fills
    int windows_slot = 0;  // which slot of tables.n_windows the current batch fills
    for (int batch_start = 0; batch_start < p.n_receive_elements; batch_start += CANDIDATES_PER_BATCH) {
        // ---- 1. Aperture test: which elements of the batch reach any point of the block ----------
        bool in_reach = false;
        if (batch_start + lane < p.n_receive_elements) {
            in_reach = element_may_contribute(p.rx_coords_m[batch_start + lane], bounds);
        }
        const unsigned reach_mask = __ballot_sync(0xffffffffu, in_reach);
        if (reach_mask == 0u) continue;  // the same for every thread of the block
        const int n_candidates = __popc(reach_mask);
        // This thread's candidate is the `candidate`-th element in reach
        const bool has_candidate = candidate < n_candidates;
        const int element = has_candidate ? batch_start + (int)__fns(reach_mask, 0, candidate + 1) : 0;

        int n_passes = 1;
        for (int window = 0;; ++window) {
            __syncthreads();  // the previous multiply phase is done with the tables

            // ---- 2. Weight phase ------------------------------------------------------------------
            PointTaps taps[tc::POINTS_PER_TILE];
            int first_sample = INT_MAX, last_sample = -1;  // over the candidate's taps
            // A thread without a candidate computes element 0's taps and discards them: skipping the
            // work with a branch costs the compiler ~35 registers, which is slower than the work.
            const float3 rx_coord_m = p.rx_coords_m[element];
#pragma unroll
            for (int point = 0; point < tc::POINTS_PER_TILE; ++point) {
                taps[point] = compute_point_taps<UseApodization>(
                    rx_coord_m, tables.points[weight_tile * tc::POINTS_PER_TILE + point], p);
                if (has_candidate && taps[point].n_taps > 0) {
                    first_sample = min(first_sample, taps[point].first_sample);
                    last_sample = max(last_sample, taps[point].first_sample + taps[point].n_taps - 1);
                }
            }
            // ... over all the tiles of the candidate (its TILES neighbouring lanes)
            first_sample = tc::lanes_min<TILES>(first_sample);
            last_sample = tc::lanes_max<TILES>(last_sample);
            const bool any_tap = last_sample >= 0;
            const int element_first_sample = any_tap ? first_sample : 0;
            const int element_windows = any_tap ? (last_sample - element_first_sample) / tc::SAMPLES_PER_WINDOW + 1 : 0;
            const bool in_this_pass = has_candidate && window < element_windows;
            // The last window may not start past the end of the packed record
            const int window_start =
                min(element_first_sample + tc::SAMPLES_PER_WINDOW * window, p.n_samples_padded - tc::SAMPLES_PER_WINDOW);
            if (in_this_pass && leads_candidate) {
                tables.weights[candidate * TILES].sample_offset = element * element_stride + window_start * LOADS_PER_SAMPLE;
                // More than one window is rare, so the atomic almost never runs
                if (window == 0 && element_windows > 1) atomicMax(&tables.n_windows[windows_slot], element_windows);
            }
            bool wrote_weight = false;
            if (in_this_pass) {
                WeightRow& table_row = tables.weights[candidate * TILES + weight_tile];
#pragma unroll
                for (int point = 0; point < tc::POINTS_PER_TILE; ++point) {
                    const WindowWeights weights = window_weights(taps[point], element_first_sample, window, window_start);
#pragma unroll
                    for (int i = 0; i < WORDS_PER_POINT; ++i) table_row.words[point][i] = weights.words[i];
                    table_row.tap_map[point] = weights.tap_map;
                    wrote_weight |= weights.any;
                }
            }
            // One atomic per candidate rather than per thread
            const unsigned candidate_wrote = tc::lanes_or<TILES>(wrote_weight ? 1u : 0u);
            if (candidate_wrote && leads_candidate) atomicOr(&tables.has_weights[mask_slot], 1u << candidate);
            __syncthreads();

            if (window == 0) {
                n_passes = max(tables.n_windows[windows_slot], 1);
                if (thread == 0) tables.n_windows[windows_slot ^ 1] = 0;  // for the next batch
            }
            unsigned pending = tables.has_weights[mask_slot];
            if (thread == 0) tables.has_weights[mask_slot ^ 1] = 0u;  // for the next pass
            mask_slot ^= 1;

            // ---- 3. Multiply phase ----------------------------------------------------------------
            if (pending && warp_has_frames) {
                uint32_t samples_high[FRAME_GROUPS][tc::MMAS_PER_FRAME_GROUP][4], samples_low[FRAME_GROUPS][tc::MMAS_PER_FRAME_GROUP][4];
                while (pending) {
                    const CandidatePair pair = pop_pair(pending);
                    load_pair_samples(samples_high, lane_samples_high, pair);
                    if constexpr (SplitData) load_pair_samples(samples_low, lane_samples_low, pair);
                    multiply_pair(samples_high, samples_low, pair);
                }
            }
            if (window + 1 >= n_passes) break;  // the same for every thread of the block
        }
        windows_slot ^= 1;
    }

    // ---- Add this lane's sums to the output ------------------------------------------------------
    // The lane holds point `row` of each tile, and columns 2 * quad and 2 * quad + 1 of each MMA.
    if (!warp_has_frames) return;
#pragma unroll
    for (int tile = 0; tile < TILES; ++tile) {
        const long long scan_idx = block_point_index(p.axes, block, tile, row);
        if (scan_idx < 0) continue;
        float* const point_out = p.beamformed + scan_idx * (long long)p.out_component_stride;
#pragma unroll
        for (int group = 0; group < FRAME_GROUPS; ++group) {
#pragma unroll
            for (int mma = 0; mma < tc::MMAS_PER_FRAME_GROUP; ++mma) {
#pragma unroll
                for (int column = 0; column < 2; ++column) {
                    const int frame_idx = first_frame + (group * tc::MMAS_PER_FRAME_GROUP + mma) * tc::FRAMES_PER_MMA + 2 * quad + column;
                    // The pair's two components; an odd RF frame count leaves the last pair without its second
                    const int component0 = 2 * frame_idx, component1 = 2 * frame_idx + 1;
                    if (component0 < p.n_components) {
                        point_out[component0] += sums[tile][group][mma][column] * p.out_scale;  // rows 0..7
                    }
                    if (component1 < p.n_components) {
                        point_out[component1] += sums[tile][group][mma][2 + column] * p.out_scale;  // rows 8..15
                    }
                }
            }
        }
    }
}
