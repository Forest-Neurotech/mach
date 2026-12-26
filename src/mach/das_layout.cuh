/**
 * @file das_layout.cuh
 * @brief How a beamform call is laid out for the kernel: the tiling of scan points and frames into
 * thread blocks, the scan grid's axes, the packed half-precision samples, and the kernel's parameters.
 *
 * Shared by the host, which chooses the layout (das_plan.cuh), and the device kernels that follow it.
 */
#pragma once

#include <cuda_runtime.h>

#include "tensor_core.cuh"

namespace tc = tensor_core;

// ---- Tiling ---------------------------------------------------------------------------------------

/**
 * @brief How much work one thread block takes: a compile-time choice.
 *
 * A warp owns `FrameGroupsPerWarp` groups of 32 frames, for all of the block's tiles. A block has
 * `TilesPerBlock` tiles of 8 scan points and, because the weight phase gives each of 32 candidate
 * elements one lane per tile, the same number of warps. More tiles per block share each loaded
 * sample between more points; more frames per block spread the weight computation over more frames.
 */
template<int FrameGroupsPerWarp, int TilesPerBlock>
struct BlockTiling {
    static constexpr int frame_groups_per_warp = FrameGroupsPerWarp;
    static constexpr int tiles_per_block = TilesPerBlock;
    static constexpr int warps_per_block = TilesPerBlock;
    static constexpr int frames_per_warp = tc::FRAMES_PER_GROUP * FrameGroupsPerWarp;
    static constexpr int frames_per_block = frames_per_warp * warps_per_block;
    static constexpr int threads_per_block = tc::WARP_SIZE * warps_per_block;
    /**
     * Thread blocks the compiler must leave room for on one multiprocessor: it caps the kernel's
     * registers per thread at (65536 registers per SM) / threads_per_block / this.
     *
     * Blocks spend much of their time waiting for memory, so the more of them a multiprocessor
     * holds, the faster it works, until the register cap makes the compiler spill. A block's
     * shared memory (BlockTables) limits the count as well, so the two are kept in step. Measured
     * on an RTX 5090 (100 KB of shared memory per SM); a GPU with more runs at least as many.
     *   - 1 tile:  the table is 5 KB, so 20 blocks fit; uncapped the kernel takes 120 registers and
     *     17 fit (16% slower at 1 to 4 frames);
     *   - 2 tiles: 8 blocks (6% faster at 33 to 64 frames than uncapped);
     *   - 4 tiles, one frame group: 3 blocks. Uncapped it takes about 170 registers, on the
     *     boundary between 2 and 3 (H100: 13% faster at 128 frames);
     *   - 4 tiles, two frame groups: uncapped. It needs 255 registers, and spills below that.
     */
    static constexpr int min_blocks_per_sm =
        (TilesPerBlock == 1) ? 20 : (TilesPerBlock == 2) ? 8 : (FrameGroupsPerWarp == 1) ? 3 : 1;
};

// ---- Scan grid ------------------------------------------------------------------------------------

/** One axis of the scan grid. */
struct GridAxis {
    int n_points;      ///< points along the axis
    long long stride;  ///< step in scan-point index between neighbours along the axis
};

/** Which axis changes slowest from one block to the next (blocks that run together are neighbours on the others). */
enum class SlowestAxis : int { Outer = 0, Tile = 1, Side = 2 };

/**
 * How blocks are laid over the scan grid:
 *   - tile:  a tile is 8 consecutive points along this axis;
 *   - side:  a block's tiles sit side by side along this axis;
 *   - outer: the axis left over.
 */
struct TileAxes {
    GridAxis tile;
    GridAxis side;
    GridAxis outer;
    SlowestAxis slowest;
};

/** Where a block sits in the scan grid. */
struct BlockPosition {
    int first_point;         ///< along the tile axis
    int first_tile;          ///< along the side axis
    long long outer_offset;  ///< scan-point index offset of its position on the outer axis
};

/**
 * @brief Position of block `block_index` (blockIdx.x) in the scan grid.
 *
 * Blocks are numbered so that the `slowest` axis varies last.
 */
__device__ __forceinline__ BlockPosition block_position(int block_index, const TileAxes& axes, int tiles_per_block) {
    const int n_tile_steps = (axes.tile.n_points + tc::POINTS_PER_TILE - 1) / tc::POINTS_PER_TILE;
    const int n_side_steps = (axes.side.n_points + tiles_per_block - 1) / tiles_per_block;
    const int n_outer_steps = axes.outer.n_points;
    int tile_step, side_step, outer_step;
    if (axes.slowest == SlowestAxis::Outer) {
        tile_step = block_index % n_tile_steps;
        side_step = (block_index / n_tile_steps) % n_side_steps;
        outer_step = block_index / n_tile_steps / n_side_steps;
    } else if (axes.slowest == SlowestAxis::Tile) {
        side_step = block_index % n_side_steps;
        outer_step = (block_index / n_side_steps) % n_outer_steps;
        tile_step = block_index / n_side_steps / n_outer_steps;
    } else {
        outer_step = block_index % n_outer_steps;
        tile_step = (block_index / n_outer_steps) % n_tile_steps;
        side_step = block_index / n_outer_steps / n_tile_steps;
    }
    return BlockPosition{tile_step * tc::POINTS_PER_TILE, side_step * tiles_per_block, outer_step * axes.outer.stride};
}

/** @brief Scan-point index of point `point` of tile `tile` of a block, or -1 if it is past the end of the grid. */
__device__ __forceinline__ long long block_point_index(const TileAxes& axes, const BlockPosition& block, int tile, int point) {
    const int along_side = block.first_tile + tile;
    const int along_tile = block.first_point + point;
    if (along_side >= axes.side.n_points || along_tile >= axes.tile.n_points) return -1;
    return block.outer_offset + along_side * axes.side.stride + along_tile * axes.tile.stride;
}

// ---- Packed samples -------------------------------------------------------------------------------
//
// The kernel reads the channel data from a half-precision copy made once per call:
//   half2 [element][frame block][sample][8 frames]
// A frame block is 8 consecutive frames, the columns of one MMA; a lane reads its column of a sample
// as one 32-bit word. Blocks rather than frames are the outer dimension so that a window of samples
// of one block is contiguous. Frames past the last one and samples past the record are zero. The
// copy is written and sized in 16-byte loads (uint4 = 4 frames).
constexpr int SLOTS_PER_FRAME_BLOCK = 8;
constexpr int SLOTS_PER_LOAD = 4;  ///< a slot is one frame's half2: a 32-bit word
constexpr int LOADS_PER_SAMPLE = SLOTS_PER_FRAME_BLOCK / SLOTS_PER_LOAD;

/** @brief Loads between consecutive frame blocks of one element. */
__host__ __device__ __forceinline__ int packed_frame_block_stride(int n_samples_padded) {
    return n_samples_padded * LOADS_PER_SAMPLE;
}
/** @brief Loads between consecutive elements. */
__host__ __device__ __forceinline__ long long packed_element_stride(int n_samples_padded, int n_frames_padded) {
    return (long long)(n_frames_padded / SLOTS_PER_FRAME_BLOCK) * packed_frame_block_stride(n_samples_padded);
}

// ---- Kernel parameters ----------------------------------------------------------------------------

/** Everything beamformKernel needs, passed by value. */
struct DasParams {
    const uint4* samples_high;       ///< packed samples (see above)
    const uint4* samples_low;        ///< their half-precision residuals (SplitData only)
    const float3* rx_coords_m;       ///< [n_receive_elements]
    const float3* scan_coords_m;     ///< [n_scan_points]
    const float* tx_arrivals_s;      ///< [n_scan_points]
    float* beamformed;               ///< [n_scan_points][out_component_stride]; components [0, n_components) are added to
    int n_receive_elements;
    int n_samples;                   ///< samples per element in the record
    int n_samples_padded;            ///< samples per element in the packed copy (at least one window)
    int n_frames;                    ///< component pairs in this pass (I/Q frames, or pairs of RF frames)
    int n_frames_padded;             ///< component pairs in the packed copy: a whole number of blocks
    int n_components;                ///< components in this pass: 2 * n_frames, or one fewer
    int out_component_stride;
    TileAxes axes;
    float sampling_freq_hz;
    float inv_sound_speed_m_s;
    float modulation_freq_rad;       ///< 2 pi modulation_freq_hz
    float f_number;
    float tukey_alpha;
    float rx_start_s;
    bool nearest;                    ///< nearest-neighbour instead of linear interpolation
    float out_scale;                 ///< undoes the power-of-two scaling of the packed samples
};
