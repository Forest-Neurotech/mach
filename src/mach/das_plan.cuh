/**
 * @file das_plan.cuh
 * @brief Host side of a beamform call on device arrays: plan the call, pack the channel data into
 * half precision and launch beamformKernel.
 *
 * A call is planned in four steps, each a function below:
 *   1. measure_data_range     the power of two that scales the data into half precision
 *   2. detect_scan_grid       the grid's axes, found from the scan points
 *   3. choose_frames_per_pass how many frames fit in device memory at once
 *   4. choose_tiling and choose_tile_axes, per pass: the thread-block shape and its orientation
 * Steps 1 and 2 read their answers back from the device, so planning waits for the stream; packing
 * and the kernel are only queued on it.
 *
 * A call keeps nothing between calls. Its device memory (the packed samples and a few counters) comes
 * from the device's memory pool and is returned, in stream order, when the call ends.
 */
#pragma once

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <cuda_runtime.h>
#include <helper_cuda.h>

// cuda::buffer (RAII, stream-ordered device memory) needs CCCL >= 3.2, bundled with nvcc 13.2+
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/stream_ref>

#include "das_kernel.cuh"
#include "das_layout.cuh"
#include "das_prepare.cuh"

/**
 * @brief Interpolation types for sensor data sampling
 */
enum class InterpolationType {
    NearestNeighbor = 0,  ///< Use nearest neighbor (no interpolation)
    Linear = 1            ///< Use linear interpolation (default)
};

/** How precisely the channel data enter the multiplies (see "Precision" in das_kernel.cuh). */
enum class Precision {
    FP16 = 0,  ///< half precision
    FP32 = 1   ///< half precision plus the rounding residuals
};

/** Where a call runs and where its device memory comes from. */
struct DeviceContext {
    cudaStream_t stream;
    cuda::stream_ref stream_ref;
    cuda::device_memory_pool_ref pool;
    cudaMemPool_t pool_handle;  ///< the same pool, for cudaMemPoolGetAttribute

    explicit DeviceContext(cudaStream_t stream, int device_id)
        : stream(stream), stream_ref(stream), pool(cuda::device_default_memory_pool(cuda::device_ref{device_id})) {
        checkCudaErrors(cudaDeviceGetDefaultMemPool(&pool_handle, device_id));
    }

    /** @brief Uninitialized device memory that is returned to the pool, in stream order, with the buffer. */
    template<typename T>
    cuda::device_buffer<T> allocate(size_t count) const {
        return cuda::make_buffer<T>(stream_ref, pool, count, cuda::no_init);
    }

    /** @brief Wait for everything queued on the stream. */
    void wait() const { checkCudaErrors(cudaStreamSynchronize(stream)); }
};

// ---- Launching ------------------------------------------------------------------------------------

template<typename Tiling, bool UseApodization, bool SplitData>
static void launch_kernel(const DasParams& p, cudaStream_t stream) {
    const long long n_tile_steps = (p.axes.tile.n_points + tc::POINTS_PER_TILE - 1) / tc::POINTS_PER_TILE;
    const long long n_side_steps = (p.axes.side.n_points + Tiling::tiles_per_block - 1) / Tiling::tiles_per_block;
    const long long n_grid_blocks = n_tile_steps * n_side_steps * p.axes.outer.n_points;
    if (n_grid_blocks > INT_MAX) throw std::runtime_error("Error: too many scan points for one call");
    DEBUG_ASSERT(p.n_frames_padded % Tiling::frames_per_block == 0);

    const dim3 grid((unsigned)n_grid_blocks, (unsigned)(p.n_frames_padded / Tiling::frames_per_block));
    const dim3 threads_per_block(tc::WARP_SIZE, Tiling::warps_per_block);
    const size_t shared_mem_size = sizeof(BlockTables<Tiling::tiles_per_block>);
    const auto kernel = beamformKernel<Tiling, UseApodization, SplitData>;
    checkCudaErrors(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_mem_size));
    kernel<<<grid, threads_per_block, shared_mem_size, stream>>>(p);
    checkCudaErrors(cudaGetLastError());
}

/** Launch beamformKernel for `Tiling` with the two run-time switches turned into template arguments. */
template<typename Tiling>
static void launch_tiling(bool use_apodization, bool split_data, const DasParams& p, cudaStream_t stream) {
    if (use_apodization) {
        if (split_data) launch_kernel<Tiling, true, true>(p, stream);
        else launch_kernel<Tiling, true, false>(p, stream);
    } else {
        if (split_data) launch_kernel<Tiling, false, true>(p, stream);
        else launch_kernel<Tiling, false, false>(p, stream);
    }
}

/** A tiling the host can choose. */
struct TilingOption {
    int frames_per_block;
    int tiles_per_block;
    void (*launch)(bool use_apodization, bool split_data, const DasParams& p, cudaStream_t stream);
};

template<typename Tiling>
static constexpr TilingOption tiling_option() {
    return TilingOption{Tiling::frames_per_block, Tiling::tiles_per_block, &launch_tiling<Tiling>};
}

/**
 * The tilings, from the most frames per block to the fewest. Measured on L4, H100, RTX PRO 6000 and
 * RTX 5090.
 */
static const TilingOption TILINGS[] = {
    tiling_option<BlockTiling<2, 4>>(),  // 256 frames per block
    tiling_option<BlockTiling<1, 4>>(),  // 128
    tiling_option<BlockTiling<1, 2>>(),  // 64
    tiling_option<BlockTiling<1, 1>>(),  // 32
};

/** @brief The largest block that `n_frames` fill more than half-way, or the smallest block. */
static const TilingOption& choose_tiling(int n_frames) {
    for (const TilingOption& option : TILINGS) {
        if (2 * n_frames > option.frames_per_block) return option;
    }
    return *(std::end(TILINGS) - 1);
}

// ---- Planning a call ------------------------------------------------------------------------------

/** How the channel data are scaled into half precision. */
struct DataScaling {
    bool all_zero;     ///< nothing to beamform
    float to_half;     ///< power of two applied when packing
    float from_half;   ///< its inverse, applied to the output
};

/**
 * @brief Measure the channel data and choose their scaling. Waits for the stream.
 * @throws std::runtime_error if the data hold NaN or infinity
 */
static DataScaling measure_data_range(const float* d_channel_data, long long n_values, const DeviceContext& device) {
    // Half precision is exact for integers up to 2^11: put the peak in [2^10, 2^11)
    constexpr int TARGET_PEAK_EXPONENT = 10;
    constexpr int THREADS = 256, VALUES_PER_THREAD = 16;

    auto d_peak_bits = device.allocate<unsigned>(1);
    checkCudaErrors(cudaMemsetAsync(d_peak_bits.data(), 0, sizeof(unsigned), device.stream));
    const long long values_per_block = (long long)THREADS * VALUES_PER_THREAD;
    dataRangeKernel<<<(unsigned)((n_values + values_per_block - 1) / values_per_block), THREADS, 0, device.stream>>>(
        d_channel_data, n_values, d_peak_bits.data());
    checkCudaErrors(cudaGetLastError());

    float peak = 0.0f;
    checkCudaErrors(cudaMemcpyAsync(&peak, d_peak_bits.data(), sizeof(float), cudaMemcpyDeviceToHost, device.stream));
    device.wait();
    if (!std::isfinite(peak)) throw std::runtime_error("Error: channel_data holds NaN or infinity");

    DataScaling scaling{peak == 0.0f, 1.0f, 1.0f};
    if (!scaling.all_zero) {
        const int peak_exponent = std::ilogb(peak);
        scaling.to_half = std::ldexp(1.0f, TARGET_PEAK_EXPONENT - peak_exponent);
        scaling.from_half = std::ldexp(1.0f, peak_exponent - TARGET_PEAK_EXPONENT);
    }
    return scaling;
}

/** @brief Device memory an allocation from the pool can use now: free on the device, or held unused by the pool. */
static size_t available_device_bytes(const DeviceContext& device) {
    size_t free_bytes = 0, total_bytes = 0;
    checkCudaErrors(cudaMemGetInfo(&free_bytes, &total_bytes));
    cuuint64_t reserved = 0, used = 0;
    checkCudaErrors(cudaMemPoolGetAttribute(device.pool_handle, cudaMemPoolAttrReservedMemCurrent, &reserved));
    checkCudaErrors(cudaMemPoolGetAttribute(device.pool_handle, cudaMemPoolAttrUsedMemCurrent, &used));
    return free_bytes + (size_t)(reserved - used);
}

/**
 * @brief Frames to beamform per pass: all of them, unless the packed samples would not fit.
 *
 * Limited by available device memory and by the kernel's 32-bit offsets into the packed samples. When
 * limited, a multiple of the largest block (or one smaller block), so that no pass pads.
 */
static int choose_frames_per_pass(uint32_t n_receive_elements, int n_samples_padded, bool split_data,
                                  const DeviceContext& device) {
    constexpr double MEMORY_FRACTION = 0.9;  // of what is available now, leaving room for the caller
    const double bytes_per_frame = (double)n_receive_elements * n_samples_padded * sizeof(__half2) * (split_data ? 2 : 1);
    const double memory_frames = MEMORY_FRACTION * (double)available_device_bytes(device) / bytes_per_frame;
    // n_receive_elements * packed_element_stride must fit an int
    const double offset_frames = (double)INT_MAX * SLOTS_PER_LOAD / ((double)n_receive_elements * n_samples_padded);
    const double max_frames = std::min(memory_frames, offset_frames);

    for (const TilingOption& option : TILINGS) {
        if (max_frames >= option.frames_per_block) {
            const double whole_blocks = std::floor(std::min(max_frames / option.frames_per_block, 1.0e6));
            return (int)whole_blocks * option.frames_per_block;
        }
    }
    throw std::runtime_error("Error: not enough free GPU memory for the half-precision channel data of " +
                             std::to_string(tc::FRAMES_PER_GROUP) + " frames (" +
                             std::to_string((size_t)(tc::FRAMES_PER_GROUP * bytes_per_frame)) + " bytes)");
}

/** The scan grid as found from the scan points: shape, index strides, and how fast the delay changes. */
struct ScanGrid {
    int shape[3];               ///< points along each axis; axis 2 is the fastest (stride 1)
    long long strides[3];
    float samples_per_step[3];  ///< largest delay change between neighbours along each axis, in samples
};

/**
 * @brief Find the scan grid's axes from the points themselves. Waits for the stream.
 *
 * Axis 2 is the leading run of evenly stepped points; axis 1 the leading run of evenly stepped starts
 * of those runs; axis 0 what is left. Whatever is found, every point is beamformed correctly: the
 * grid only decides how the points are grouped into tiles. Points with no structure come out as
 * whatever short runs happen to line up, with large delay steps, and are slow but correct.
 */
static ScanGrid detect_scan_grid(const float3* d_scan_coords_m, const float* d_tx_arrivals_s, long long n_scan_points,
                                 float sampling_freq_hz, float inv_sound_speed_m_s, const DeviceContext& device) {
    constexpr int THREADS = 256;
    auto d_run_length = device.allocate<unsigned>(1);
    auto leading_run = [&](long long stride, long long n_points) -> long long {
        if (n_points < 3) return n_points;
        unsigned run_length = UINT_MAX;
        checkCudaErrors(cudaMemsetAsync(d_run_length.data(), 0xff, sizeof(unsigned), device.stream));  // UINT_MAX
        gridRunLengthKernel<<<(unsigned)((n_points + THREADS - 1) / THREADS), THREADS, 0, device.stream>>>(
            d_scan_coords_m, stride, n_points, d_run_length.data());
        checkCudaErrors(cudaGetLastError());
        checkCudaErrors(cudaMemcpyAsync(&run_length, d_run_length.data(), sizeof(unsigned), cudaMemcpyDeviceToHost,
                                        device.stream));
        device.wait();
        return std::min<long long>(run_length, n_points);
    };

    long long n2 = leading_run(1, n_scan_points);
    if (n2 < 2 || n_scan_points % n2 != 0) n2 = n_scan_points;  // not a grid: one long axis
    const long long n_runs = n_scan_points / n2;
    long long n1 = leading_run(n2, n_runs);
    if (n1 < 1 || n_runs % n1 != 0) n1 = n_runs;
    const long long n0 = n_runs / n1;
    if (n0 > INT_MAX || n1 > INT_MAX || n2 > INT_MAX) throw std::runtime_error("Error: too many scan points for one call");

    ScanGrid grid{{(int)n0, (int)n1, (int)n2}, {n1 * n2, n2, 1}, {0.0f, 0.0f, 0.0f}};
    auto d_step_bits = device.allocate<unsigned>(3);
    checkCudaErrors(cudaMemsetAsync(d_step_bits.data(), 0, 3 * sizeof(unsigned), device.stream));
    gridDelayStepKernel<<<(unsigned)((n_scan_points + THREADS - 1) / THREADS), THREADS, 0, device.stream>>>(
        d_scan_coords_m, d_tx_arrivals_s, grid.shape[0], grid.shape[1], grid.shape[2], sampling_freq_hz,
        inv_sound_speed_m_s, d_step_bits.data());
    checkCudaErrors(cudaGetLastError());
    checkCudaErrors(cudaMemcpyAsync(grid.samples_per_step, d_step_bits.data(), sizeof(grid.samples_per_step),
                                    cudaMemcpyDeviceToHost, device.stream));
    device.wait();
    return grid;
}

/**
 * @brief Choose the grid axes along which tiles run and sit side by side.
 *
 * The cost of an orientation is estimated as (windows of 8 samples that a block's delays span) x
 * (padding of the last tile along the tile axis). The fastest axis for tiles with the next one for
 * their neighbours is the natural order in memory: it is the default and wins near-ties.
 *
 * Blocks are then numbered so that the axis with the largest end-to-end delay change varies slowest:
 * blocks that run at the same time then read the same samples of each element.
 */
static TileAxes choose_tile_axes(const ScanGrid& grid, int tiles_per_block) {
    constexpr double MIN_GAIN = 0.03;  // an orientation must be this much cheaper to displace an earlier one
    // What a tile past the end of the side axis costs: its multiplies are wasted, but that is only
    // the sharing of loaded samples, so it weighs a quarter of a wasted row.
    constexpr double SIDE_PADDING_WEIGHT = 0.25;
    static const int orientations[6][2] = {{2, 1}, {2, 0}, {1, 0}, {1, 2}, {0, 1}, {0, 2}};  // {tile, side}

    int tile_axis = 2, side_axis = 1;
    double best_cost = 1e300;
    for (const auto& orientation : orientations) {
        const int n_tile = grid.shape[orientation[0]], n_side = grid.shape[orientation[1]];
        // Delay span of a block, in samples: 7 steps along the tile and tiles_per_block - 1 across
        const double span = (tc::POINTS_PER_TILE - 1) * (double)grid.samples_per_step[orientation[0]] +
                            (tiles_per_block - 1) * (double)grid.samples_per_step[orientation[1]] + 1.0;
        const double windows = std::floor(std::min(span, 1.0e6) / tc::SAMPLES_PER_WINDOW) + 1.0;
        const int n_tile_padded = (n_tile + tc::POINTS_PER_TILE - 1) / tc::POINTS_PER_TILE * tc::POINTS_PER_TILE;
        const double tile_padding = (double)n_tile_padded / n_tile;
        const double cost = windows * tile_padding * (1.0 + SIDE_PADDING_WEIGHT / std::min(n_side, tiles_per_block));
        if (cost < best_cost * (1.0 - MIN_GAIN)) {
            best_cost = cost;
            tile_axis = orientation[0];
            side_axis = orientation[1];
        }
    }
    const int outer_axis = 3 - tile_axis - side_axis;

    auto delay_extent = [&](int axis) { return (double)grid.samples_per_step[axis] * grid.shape[axis]; };
    const double tile_extent = delay_extent(tile_axis), side_extent = delay_extent(side_axis),
                 outer_extent = delay_extent(outer_axis);
    SlowestAxis slowest = SlowestAxis::Side;
    if (tile_extent >= side_extent && tile_extent >= outer_extent) slowest = SlowestAxis::Tile;
    else if (outer_extent >= side_extent) slowest = SlowestAxis::Outer;

    auto axis = [&](int index) { return GridAxis{grid.shape[index], grid.strides[index]}; };
    return TileAxes{axis(tile_axis), axis(side_axis), axis(outer_axis), slowest};
}

// ---- A call ---------------------------------------------------------------------------------------

/** A beamform call on device arrays, with the channel data and the output addressed in components. */
struct DasCall {
    const float* d_channel_data;    ///< [n_receive_elements][n_samples][n_components]
    const float3* d_rx_coords_m;    ///< [n_receive_elements]
    const float3* d_scan_coords_m;  ///< [n_scan_points]
    const float* d_tx_arrivals_s;   ///< [n_scan_points]
    float* d_out;                   ///< [n_scan_points][n_components]; added to
    uint32_t n_receive_elements;
    uint32_t n_samples;
    uint64_t n_scan_points;
    uint32_t n_components;          ///< 2 per I/Q frame, 1 per RF frame
    float f_number;
    float rx_start_s;
    float sampling_freq_hz;
    float sound_speed_m_s;
    float modulation_freq_hz;
    float tukey_alpha;
    bool nearest;                   ///< nearest-neighbour instead of linear interpolation
    bool split_data;                ///< multiply the data's half-precision rounding residuals too
};

/** @brief Queue the packing of one pass of frames into `d_packed_high` (and `d_packed_low`, if not null). */
static void pack_samples(const DasCall& call, uint4* d_packed_high, uint4* d_packed_low, int n_samples_padded,
                         uint32_t first_frame, int n_pass_components, int n_frames_padded, float scale,
                         cudaStream_t stream) {
    constexpr int THREADS = 256;
    const long long n_threads =
        (long long)call.n_receive_elements * n_samples_padded * (n_frames_padded / SLOTS_PER_FRAME_BLOCK);
    packSamplesKernel<<<(unsigned)((n_threads + THREADS - 1) / THREADS), THREADS, 0, stream>>>(
        call.d_channel_data, d_packed_high, d_packed_low, (int)call.n_receive_elements, (int)call.n_samples,
        n_samples_padded, (int)call.n_components, 2 * (int)first_frame, n_pass_components, n_frames_padded, scale);
    checkCudaErrors(cudaGetLastError());
}

/**
 * @brief Plan a call, then pack and launch each pass of frames on the stream.
 *
 * Returns once the last pass is queued; the stream then holds the kernel and the release of the
 * call's device memory.
 */
static void beamform_components(const DasCall& call, const DeviceContext& device) {
    if (call.tukey_alpha < 0.0f || call.tukey_alpha > 1.0f) {
        throw std::runtime_error("Error: tukey_alpha must be in range [0, 1], but got " +
                                std::to_string(call.tukey_alpha));
    }
    if (call.n_receive_elements == 0 || call.n_samples == 0 || call.n_scan_points == 0 || call.n_components == 0) return;
    const uint32_t n_frames = (call.n_components + 1) / 2;  // component pairs
    const float inv_sound_speed_m_s = 1.0f / call.sound_speed_m_s;
    const int n_samples_padded = (int)std::max<uint32_t>(call.n_samples, tc::SAMPLES_PER_WINDOW);

    const DataScaling scaling = measure_data_range(
        call.d_channel_data, (long long)call.n_receive_elements * call.n_samples * call.n_components, device);
    if (scaling.all_zero) return;  // nothing to add
    const ScanGrid grid = detect_scan_grid(call.d_scan_coords_m, call.d_tx_arrivals_s, (long long)call.n_scan_points,
                                           call.sampling_freq_hz, inv_sound_speed_m_s, device);
    const int frames_per_pass = choose_frames_per_pass(call.n_receive_elements, n_samples_padded, call.split_data, device);

    for (uint32_t first_frame = 0; first_frame < n_frames; first_frame += (uint32_t)frames_per_pass) {
        const int n_pass_frames = (int)std::min<uint32_t>((uint32_t)frames_per_pass, n_frames - first_frame);
        const int n_pass_components = (int)std::min<uint32_t>(2u * n_pass_frames, call.n_components - 2u * first_frame);
        const TilingOption& tiling = choose_tiling(n_pass_frames);
        const int n_frames_padded =
            (n_pass_frames + tiling.frames_per_block - 1) / tiling.frames_per_block * tiling.frames_per_block;

        // This pass's packed samples: the high parts, then (if split) the residuals. The buffer is
        // returned to the pool in stream order, so the next pass or call can reuse it.
        const size_t packed_loads = (size_t)call.n_receive_elements * n_samples_padded * n_frames_padded *
                                    sizeof(__half2) / sizeof(uint4);
        auto d_packed = device.allocate<uint4>(packed_loads * (call.split_data ? 2 : 1));
        uint4* const d_packed_high = d_packed.data();
        uint4* const d_packed_low = call.split_data ? d_packed.data() + packed_loads : nullptr;
        pack_samples(call, d_packed_high, d_packed_low, n_samples_padded, first_frame, n_pass_components,
                     n_frames_padded, scaling.to_half, device.stream);

        DasParams params;
        params.samples_high = d_packed_high;
        params.samples_low = call.split_data ? d_packed_low : d_packed_high;  // unused without SplitData
        params.rx_coords_m = call.d_rx_coords_m;
        params.scan_coords_m = call.d_scan_coords_m;
        params.tx_arrivals_s = call.d_tx_arrivals_s;
        params.beamformed = call.d_out + 2 * first_frame;  // starting at this pass's first component
        params.n_receive_elements = (int)call.n_receive_elements;
        params.n_samples = (int)call.n_samples;
        params.n_samples_padded = n_samples_padded;
        params.n_frames = n_pass_frames;
        params.n_frames_padded = n_frames_padded;
        params.n_components = n_pass_components;
        params.out_component_stride = (int)call.n_components;
        params.axes = choose_tile_axes(grid, tiling.tiles_per_block);
        params.sampling_freq_hz = call.sampling_freq_hz;
        params.inv_sound_speed_m_s = inv_sound_speed_m_s;
        params.modulation_freq_rad = 2.0f * PI * call.modulation_freq_hz;
        params.f_number = call.f_number;
        params.tukey_alpha = call.tukey_alpha;
        params.rx_start_s = call.rx_start_s;
        params.nearest = call.nearest;
        params.out_scale = scaling.from_half;
        tiling.launch(call.tukey_alpha > 0.0f, call.split_data, params, device.stream);
    }
}

/**
 * @brief Delay-and-sum beamforming of device arrays. Adds to d_out.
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
 * @param modulation_freq_hz Modulation frequency (Hz); ignored for RF data
 * @param tukey_alpha Tukey window alpha for apodization (0=no apodization, 1=full apodization)
 * @param interp_type Interpolation method for sensor data sampling
 * @param precision Precision of the channel data inside the kernel
 * @param stream CUDA stream to run on. Planning waits for this stream; the kernel is queued on it
 *        and runs asynchronously.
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
    Precision precision,
    cudaStream_t stream
) {
    static_assert(std::is_same_v<DataType, float> || std::is_same_v<DataType, float2>,
                  "DataType must be float (for RF data) or float2 (for I/Q data)");

    // The kernel takes both kinds of data as components (see "Components and pairs" in
    // das_kernel.cuh): an I/Q frame is two, an RF frame is one. RF data have no phase rotation.
    constexpr bool is_complex = std::is_same_v<DataType, float2>;
    constexpr uint32_t components_per_frame = is_complex ? 2 : 1;
    if (n_frames > UINT32_MAX / components_per_frame) {
        throw std::runtime_error("Error: too many frames (" + std::to_string(n_frames) + ")");
    }

    DasCall call;
    call.d_channel_data = reinterpret_cast<const float*>(d_channel_data);
    call.d_rx_coords_m = d_rx_coords_m;
    call.d_scan_coords_m = d_scan_coords_m;
    call.d_tx_arrivals_s = d_tx_arrivals_s;
    call.d_out = reinterpret_cast<float*>(d_out);
    call.n_receive_elements = n_receive_elements;
    call.n_samples = n_samples;
    call.n_scan_points = n_output_voxels;
    call.n_components = n_frames * components_per_frame;
    call.f_number = f_number;
    call.rx_start_s = rx_start_s;
    call.sampling_freq_hz = sampling_freq_hz;
    call.sound_speed_m_s = sound_speed_m_s;
    call.modulation_freq_hz = is_complex ? modulation_freq_hz : 0.0f;
    call.tukey_alpha = tukey_alpha;
    call.nearest = interp_type == InterpolationType::NearestNeighbor;
    call.split_data = precision == Precision::FP32;

    int device_id = 0;
    checkCudaErrors(cudaGetDevice(&device_id));
    beamform_components(call, DeviceContext(stream, device_id));
}
