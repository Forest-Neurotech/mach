/**
 * @file tensor_core.cuh
 * @brief Building blocks for running delay-and-sum on tensor cores.
 *
 * Everything that depends on how the sparse half-precision matrix multiply (MMA) lays its operands
 * out across a warp lives here, so that the beamforming kernel in kernel.cu can be read without
 * knowing the bit-level details.
 *
 * The instruction: mma.sp m16n8k32, D (16 x 8, FP32) = A (16 x 32, FP16, 2:4 sparse) * B (32 x 8, FP16).
 * One warp executes it; lane `4 * row + quad` holds
 *   - A: the two nonzeros of sparsity group `quad` (and `quad + 4`) for rows `row` and `row + 8`,
 *   - B: K entries `2 * quad, 2 * quad + 1` (+ 8, 16, 24) of column `row`,
 *   - D: columns `2 * quad, 2 * quad + 1` of rows `row` and `row + 8`.
 *
 * How delay-and-sum uses it (one MMA = 8 scan points x 2 receive elements x 8 pairs of components):
 *   - rows:    row p is component 0 of point p's output, row p + 8 component 1;
 *   - K:       two receive elements, each a window of 8 consecutive samples x (component 0, component 1);
 *   - columns: 8 pairs of components.
 * A pair of components is an I/Q frame's (real, imaginary) part, or two consecutive RF frames; the
 * names below say "real" and "imaginary" where only I/Q's rotation makes the two differ.
 * A point interpolates between two adjacent samples of an element, so its row has at most two
 * nonzero component pairs per element. Storing the window's samples in the order
 * [0, 2, 1, 3, 4, 6, 5, 7] puts adjacent samples in different groups of four K entries, which is
 * exactly the 2:4 structure the sparse MMA requires.
 */
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace tensor_core {

constexpr int WARP_SIZE = 32;

// ---- What one MMA covers ------------------------------------------------------------------------
constexpr int POINTS_PER_TILE = 8;      ///< scan points per MMA (16 rows: two components each)
constexpr int SAMPLES_PER_WINDOW = 8;   ///< consecutive samples of one element in the K dimension
constexpr int ELEMENTS_PER_MMA = 2;     ///< receive elements in the K dimension (2 * 8 * 2 = 32)
constexpr int FRAMES_PER_MMA = 8;       ///< columns: pairs of components (I/Q frames, or pairs of RF frames)
/// Lanes fetch frames in 16-byte loads of four half2, one per MMA: a frame group is 4 MMAs.
constexpr int MMAS_PER_FRAME_GROUP = 4;
constexpr int FRAMES_PER_GROUP = FRAMES_PER_MMA * MMAS_PER_FRAME_GROUP;  // 32
/// A sparsity group is 4 K entries = 2 samples x (real, imaginary), of which one sample is nonzero.
constexpr int GROUPS_PER_WINDOW = SAMPLES_PER_WINDOW / 2;  // 4

// ---- Lane roles ---------------------------------------------------------------------------------
/** @brief The MMA row (and column of B / frame within an MMA) this lane holds: 0..7. */
__device__ __forceinline__ int fragment_row(int lane) { return lane >> 2; }
/** @brief Which quarter of the K / column range this lane holds: 0..3. */
__device__ __forceinline__ int fragment_quad(int lane) { return lane & 3; }

// ---- Sample order within a window ---------------------------------------------------------------
// Window offset:   0  1  2  3  4  5  6  7
// sparsity group:  0  1  0  1  2  3  2  3
// slot in group:   0  0  1  1  0  0  1  1
/** @brief Sparsity group (0..3) of the sample at `window_offset` (0..7). */
__device__ __forceinline__ int sparsity_group(int window_offset) {
    return ((window_offset >> 2) << 1) | (window_offset & 1);
}
/** @brief Slot (0 or 1) within its sparsity group of the sample at `window_offset`. */
__device__ __forceinline__ int slot_in_group(int window_offset) { return (window_offset >> 1) & 1; }
/** @brief Window offset of the sample stored at K position `position` (0..7): 0, 2, 1, 3, 4, 6, 5, 7. */
__device__ __forceinline__ int window_offset_at(int position) {
    return (position & 4) | ((position & 1) << 1) | ((position >> 1) & 1);
}

// ---- Sparsity metadata --------------------------------------------------------------------------
// 4 bits per group: the K indices (2 bits each) of its two nonzeros. A sample's (real, imaginary)
// pair in slot 0 is indices (0, 1) = 0b0100; in slot 1 it is indices (2, 3) = 0b1110.
constexpr uint32_t METADATA_SLOT0 = 0x4u;
constexpr uint32_t METADATA_SLOT1 = 0xEu;
/// Metadata of one element's window (4 groups) with every group pointing at slot 0.
constexpr uint32_t METADATA_ALL_SLOT0 = 0x4444u;

// ---- A point's two taps in a window ---------------------------------------------------------------
// A point reads two adjacent samples of an element, which are in different sparsity groups. Its
// 16-bit "tap map" says what each group of one window holds, in 4 bits per group:
//   bit 0:     the slot of the group's nonzero (as in the metadata);
//   bits 1..2: which tap that is: NO_TAP, FIRST_TAP or SECOND_TAP.
constexpr uint32_t NO_TAP = 0u, FIRST_TAP = 1u, SECOND_TAP = 2u;
constexpr uint16_t TAP_MAP_EMPTY = 0u;

/** @brief `tap_map` with `tap` (FIRST_TAP or SECOND_TAP) at `window_offset` (0..7). */
__device__ __forceinline__ uint16_t add_tap(uint16_t tap_map, int window_offset, uint32_t tap) {
    return (uint16_t)(tap_map | ((slot_in_group(window_offset) | (tap << 1)) << (4 * sparsity_group(window_offset))));
}
/** @brief Which tap sparsity group `group` holds: NO_TAP, FIRST_TAP or SECOND_TAP. */
__device__ __forceinline__ uint32_t tap_in_group(uint32_t tap_map, int group) { return (tap_map >> (4 * group + 1)) & 3u; }
/** @brief The window's metadata: METADATA_SLOT0 or METADATA_SLOT1 per group. */
__device__ __forceinline__ uint32_t window_metadata(uint32_t tap_map) {
    return METADATA_ALL_SLOT0 | ((tap_map & 0x1111u) * (METADATA_SLOT1 ^ METADATA_SLOT0));
}

/** @brief The MMA's metadata word from one element's 16-bit window metadata (same for both row halves). */
__device__ __forceinline__ uint32_t mma_metadata(uint32_t window_metadata) {
    return window_metadata | (window_metadata << 16);
}

// ---- Frame order --------------------------------------------------------------------------------
// The packed samples store a group of 32 frames so that one lane's 16-byte load is its column of
// four MMAs: slot 4 * column + mma holds frame 8 * mma + column.
/** @brief Frame (0..31, within its group) stored in `slot` (0..31) of the packed samples. */
__host__ __device__ __forceinline__ int frame_in_slot(int slot) {
    return FRAMES_PER_MMA * (slot % MMAS_PER_FRAME_GROUP) + slot / MMAS_PER_FRAME_GROUP;
}

// ---- Half-precision words -----------------------------------------------------------------------
/** @brief The 32 bits of a half2. */
__device__ __forceinline__ uint32_t half2_bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

/** @brief Word `i` (0..3) of a 16-byte load. */
__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

/** A value as two half-precision words: `high` is the value rounded, `low` the rounding residual. */
struct SplitHalf2 {
    uint32_t high;
    uint32_t low;
};

/**
 * @brief Split a complex value into a half-precision part and its residual.
 *
 * high + low reproduces the value to about 2^-22 relative, against 2^-11 for `high` alone.
 */
__device__ __forceinline__ SplitHalf2 split_half2(float2 value) {
    const __half2 high = __floats2half2_rn(value.x, value.y);
    const float2 rounded = __half22float2(high);
    const __half2 low = __floats2half2_rn(value.x - rounded.x, value.y - rounded.y);
    return SplitHalf2{half2_bits(high), half2_bits(low)};
}

/**
 * @brief A-operand word of the second component's output row from that of the first's.
 *
 * The 2 x 2 weight block of a pair of components is a complex weight w (real when there is no
 * rotation): the first row multiplies (x_0, x_1) by (w_re, -w_im) and the second by (w_im, w_re).
 * So swap the two halves and flip the sign of the new low half.
 */
__device__ __forceinline__ uint32_t imaginary_row(uint32_t real_row) {
    return __byte_perm(real_row, 0, 0x1032) ^ 0x8000u;
}

// ---- Reductions over neighbouring lanes ---------------------------------------------------------
// Over each aligned run of `Span` lanes (a power of two, up to the whole warp). Every lane of the warp
// must call these together.
template<int Span>
__device__ __forceinline__ int lanes_min(int v) {
#pragma unroll
    for (int offset = 1; offset < Span; offset <<= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}
template<int Span>
__device__ __forceinline__ int lanes_max(int v) {
#pragma unroll
    for (int offset = 1; offset < Span; offset <<= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}
template<int Span>
__device__ __forceinline__ float lanes_min(float v) {
#pragma unroll
    for (int offset = 1; offset < Span; offset <<= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}
template<int Span>
__device__ __forceinline__ float lanes_max(float v) {
#pragma unroll
    for (int offset = 1; offset < Span; offset <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}
template<int Span>
__device__ __forceinline__ unsigned lanes_or(unsigned v) {
#pragma unroll
    for (int offset = 1; offset < Span; offset <<= 1) v |= __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// ---- The multiply -------------------------------------------------------------------------------
/** One lane's operands of a sparse MMA: A for (rows, element) = (real, 0), (imag, 0), (real, 1), (imag, 1). */
struct MmaWeights {
    uint32_t a[4];
    uint32_t metadata;
};

/**
 * @brief d = A * B: sparse half-precision multiply with an FP32 result, starting from zero.
 * @param[out] d This lane's four outputs: (real, imaginary) x two frames.
 */
__device__ __forceinline__ void mma_sparse(float (&d)[4], const MmaWeights& w, uint32_t b0, uint32_t b1, uint32_t b2,
                                           uint32_t b3) {
    const float zero = 0.0f;
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%13,%13,%13,%13}, %12, 0x0;"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(w.a[0]), "r"(w.a[1]), "r"(w.a[2]), "r"(w.a[3]), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(w.metadata),
          "f"(zero));
}

/** @brief d += A * B (the tensor core's own FP32 accumulate, which truncates: use for a few terms only). */
__device__ __forceinline__ void mma_sparse_add(float (&d)[4], const MmaWeights& w, uint32_t b0, uint32_t b1,
                                               uint32_t b2, uint32_t b3) {
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(w.a[0]), "r"(w.a[1]), "r"(w.a[2]), "r"(w.a[3]), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(w.metadata));
}

}  // namespace tensor_core
