// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
// Shared metadata read invalidates the reused L1 address before loading the next value.
#include "ttnn/operations/transformer/sdpa/device/kernels/dataflow/metadata_scalar_read.hpp"
#include "topk_large_indices_metadata.hpp"
#include "topk_large_indices_runtime_args.hpp"

namespace {

// A DRAM read lands only at an L1 address equal to its source modulo this; every DRAM page starts aligned to it.
constexpr uint32_t dram_alignment = 64;

// Hands the compute one chunk of -inf, so a row or half with nothing to read reduces to sentinels.
template <uint32_t tiles_per_chunk, uint32_t tile_bytes>
FORCE_INLINE void push_neginf_chunk(CircularBuffer& input_cb) {
    constexpr uint32_t neginf_bf16_pair = 0xFF80FF80u;
    input_cb.reserve_back(tiles_per_chunk);
    auto* chunk_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(input_cb.get_write_ptr());
    for (uint32_t word = 0; word < tiles_per_chunk * tile_bytes / sizeof(uint32_t); ++word) {
        chunk_words[word] = neginf_bf16_pair;
    }
    // Order the fill ahead of the push, as the metadata mailbox does.
    clobber_all_memory();
    input_cb.push_back(tiles_per_chunk);
}

}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(topk_common_args::input_address);
    const uint32_t start_row = get_arg_val<uint32_t>(topk_core_args::reader_start_row);
    const uint32_t num_rows = get_arg_val<uint32_t>(topk_core_args::reader_num_rows);
    constexpr bool row_split = get_named_compile_time_arg_val("row_split") != 0;
    const uint32_t split_row = row_split ? get_arg_val<uint32_t>(topk_core_args::reader_split_row) : 0;
    const bool has_split = row_split && get_arg_val<uint32_t>(topk_core_args::reader_has_split) != 0;
    const bool second_half = row_split && get_arg_val<uint32_t>(topk_core_args::reader_second_half) != 0;
    uint32_t search_len = get_common_arg_val<uint32_t>(topk_common_args::search_length);
    const uint32_t input_page_bytes = get_common_arg_val<uint32_t>(topk_common_args::input_row_bytes);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t tiles_per_chunk = get_compile_time_arg_val(3);
    constexpr uint32_t element_bytes = sizeof(uint16_t);  // input is validated as BFLOAT16
    constexpr uint32_t llk_k = chunk_bytes / element_bytes;
    constexpr auto input_args = TensorAccessorArgs<4>();
    constexpr uint32_t metadata_args_base = input_args.next_compile_time_args_offset();
    // THE metadata-mode selector for this kernel. One flag, not one per metadata argument: the host
    // validates the metadata tensors as a group, so inside this mode every metadata read is legal.
    constexpr bool metadata_mode = get_compile_time_arg_val(metadata_args_base) != 0;
    constexpr uint32_t meta_cb = get_compile_time_arg_val(metadata_args_base + 1);
    constexpr uint32_t meta_offset = get_compile_time_arg_val(metadata_args_base + 2);
    constexpr auto meta_args = TensorAccessorArgs<metadata_args_base + 3>();
    // Real-token-end block, appended after the accessor above so those offsets are untouched.
    constexpr uint32_t vend_args_base = meta_args.next_compile_time_args_offset();
    constexpr auto vend_args = TensorAccessorArgs<vend_args_base>();
    // Row-range table block, appended after the real-token-end accessor.
    constexpr auto range_args = TensorAccessorArgs<vend_args.next_compile_time_args_offset()>();
    constexpr bool row_ranges = get_named_compile_time_arg_val("row_ranges") != 0;

    const auto input = TensorAccessor(input_args, src_addr, input_page_bytes);
    const uint32_t input_width = input_page_bytes / element_bytes;
    CircularBuffer input_cb(cb_in);
    Noc noc;

    if constexpr (row_ranges) {
        // Each row reads its own window [start, start + length) of the row, taken from the table at this dispatch.
        const uint32_t first_row = get_arg_val<uint32_t>(topk_range_core_args::reader_first_row);
        const uint32_t range_rows = get_arg_val<uint32_t>(topk_range_core_args::reader_num_rows);
        const uint32_t row_stride = get_arg_val<uint32_t>(topk_range_core_args::reader_row_stride);
        const bool paired = get_arg_val<uint32_t>(topk_range_core_args::reader_paired) != 0;
        const bool range_second_half = paired && get_arg_val<uint32_t>(topk_range_core_args::reader_second_half) != 0;
        constexpr uint32_t range_entry_bytes = 2 * sizeof(uint32_t);
        const auto ranges = TensorAccessor(
            range_args, get_common_arg_val<uint32_t>(topk_common_args::row_range_address), range_entry_bytes);
        CircularBuffer mailbox_cb(meta_cb);
        CircularBuffer row_info_cb(get_named_compile_time_arg_val("cb_row_info"));
        CircularBuffer stage_cb(get_named_compile_time_arg_val("cb_stage"));
        // Scratch, never pushed: the table entry's landing page, then a chunk read from an aligned DRAM address.
        stage_cb.reserve_back(1);
        const uint32_t entry_l1 = (stage_cb.get_write_ptr() + dram_alignment - 1) & ~(dram_alignment - 1);
        const uint32_t stage_l1 = entry_l1 + dram_alignment;

        for (uint32_t local_row = 0; local_row < range_rows; ++local_row) {
            const uint32_t row = first_row + local_row * row_stride;
            // The table sits at a fixed address the host rewrites between replays: barrier, drop the cached line,
            // then a volatile load, as trace_metadata::read_metadata_scalar_u32 does for one scalar.
            noc.async_read(ranges, CoreLocalMem<uint8_t>(entry_l1), range_entry_bytes, {.page_id = row}, {});
            noc.async_read_barrier();
            invalidate_l1_cache();
            const uint32_t start = CoreLocalMem<volatile uint32_t>(entry_l1)[0];
            const uint32_t requested = CoreLocalMem<volatile uint32_t>(entry_l1)[1];
            // Watcher-only; a start off the granularity reads nothing in any build, so no read leaves the row.
            ASSERT(start % 8 == 0);
            const uint32_t length = topk_range_length(start, requested, input_width);
            const TopkRangeRowBounds bounds = topk_range_row_bounds(start, length, llk_k, paired, range_second_half);

            mailbox_cb.reserve_back(1);
            row_info_cb.reserve_back(1);
            CoreLocalMem<TopkRangeRowBounds> mailbox(mailbox_cb.get_write_ptr());
            mailbox->first_chunk = bounds.first_chunk;
            mailbox->num_chunks = bounds.num_chunks;
            mailbox->tail_elements = bounds.tail_elements;
            mailbox->mode = bounds.mode;
            mailbox->start = bounds.start;
            CoreLocalMem<TopkRangeRowInfo> info(row_info_cb.get_write_ptr());
            info->mode = bounds.mode;
            info->row = row;
            clobber_all_memory();
            mailbox_cb.push_back(1);
            row_info_cb.push_back(1);

            if (bounds.mode == static_cast<uint32_t>(TopkRangeRowMode::Skip)) {
                continue;
            }
            if (length == 0) {
                push_neginf_chunk<tiles_per_chunk, tile_bytes>(input_cb);
                continue;
            }
            const uint32_t window_offset = start * element_bytes;
            // A start that is a multiple of 8 but not of 32 is 16 B aligned, off the DRAM alignment: read the
            // chunk from the aligned address below it into the stage, then move it to the slot with a local copy.
            const uint32_t misalign = window_offset % dram_alignment;
            const uint32_t tail_chunk_bytes = bounds.tail_elements * element_bytes;
            for (uint32_t chunk = 0; chunk < bounds.num_chunks; ++chunk) {
                const uint32_t chunk_offset = window_offset + (bounds.first_chunk + chunk) * chunk_bytes;
                const uint32_t active_chunk_bytes = (chunk + 1 == bounds.num_chunks) ? tail_chunk_bytes : chunk_bytes;
                input_cb.reserve_back(tiles_per_chunk);
                if (misalign == 0) {
                    for (uint32_t tile = 0; tile < tiles_per_chunk; ++tile) {
                        const uint32_t tile_offset = tile * tile_bytes;
                        if (tile_offset >= active_chunk_bytes) {
                            break;
                        }
                        const uint32_t remaining = active_chunk_bytes - tile_offset;
                        noc.async_read(
                            input,
                            input_cb,
                            remaining < tile_bytes ? remaining : tile_bytes,
                            {.page_id = row, .offset_bytes = chunk_offset + tile_offset},
                            {.offset_bytes = tile_offset});
                    }
                } else {
                    noc_async_read(
                        input.get_noc_addr(row, chunk_offset - misalign), stage_l1, active_chunk_bytes + misalign);
                    noc_async_read_barrier();
                    noc_async_read(get_noc_addr(stage_l1 + misalign), input_cb.get_write_ptr(), active_chunk_bytes);
                }
                noc.async_read_barrier();
                input_cb.push_back(tiles_per_chunk);
            }
        }
        return;
    }

    TopkMetadataBounds bounds;
    TopkSegmentBounds whole;
    TopkSegmentBounds split;
    if constexpr (metadata_mode) {
        CircularBuffer meta_cb_obj(meta_cb);
        meta_cb_obj.reserve_back(1);
        const uint32_t scratch = meta_cb_obj.get_write_ptr();
        const uint32_t metadata_length = trace_metadata::read_metadata_scalar_u32(
            noc, meta_args, get_common_arg_val<uint32_t>(topk_common_args::metadata_address), scratch);
        // Validate before addition so the offset cannot wrap and no malformed metadata can produce a NoC read
        // outside the input row. ASSERT is watcher-gated, so it compiles to nothing in a normal build; pair it
        // with a clamp, as bounded_kv_actual_isl / bounded_cache_batch_idx do, or the bound would hold only
        // under the watcher. Clamping to input_width also matches the score kernel's coupled derivation, which
        // saturates its own extent (kv_len_tiles is clamped to k_len_tiles) rather than reading past the row.
        const bool metadata_valid = meta_offset <= input_width && metadata_length <= input_width - meta_offset &&
                                    (metadata_length != 0 || meta_offset != 0);
        ASSERT(metadata_valid);
        search_len = metadata_valid ? metadata_length + meta_offset : input_width;
        // 0 = no bound supplied (full chunk): the host zeroes the slot rather than compiling a second
        // variant, so presence costs a compare here instead of a program hash split.
        const uint32_t valid_end_addr = get_common_arg_val<uint32_t>(topk_common_args::valid_end_address);
        if (valid_end_addr != 0) {
            // Same scratch page as the read above: the helper invalidates the L1 line before loading, which
            // is exactly what it documents for a reused address.
            const uint32_t valid_end =
                trace_metadata::read_metadata_scalar_u32(noc, vend_args, valid_end_addr, scratch);
            const uint32_t capped = ((valid_end + 31) / 32) * 32;
            if (capped < search_len) {
                search_len = capped;
            }
        }
        bounds = calculate_topk_bounds(search_len, llk_k);
        whole = whole_row_bounds(bounds);
        CoreLocalMem<TopkMetadataBounds> mailbox(scratch);
        mailbox->num_chunks = whole.num_chunks;
        mailbox->tail_elements = whole.tail_elements;
        if constexpr (row_split) {
            // The compute also needs this core's half of the split row.
            split = half_bounds(bounds, llk_k, second_half);
            CoreLocalMem<TopkMetadataBounds> split_mailbox(scratch + sizeof(TopkMetadataBounds));
            split_mailbox->num_chunks = split.num_chunks;
            split_mailbox->tail_elements = split.tail_elements;
        }
        clobber_all_memory();
        meta_cb_obj.push_back(1);
    } else {
        bounds = calculate_topk_bounds(search_len, llk_k);
        whole = whole_row_bounds(bounds);
        if constexpr (row_split) {
            split = half_bounds(bounds, llk_k, second_half);
        }
    }

    // One loop for both: without a split row, has_split is false and every row takes the whole-row bounds.
    const uint32_t num_whole_rows = has_split ? num_rows - 1 : num_rows;
    for (uint32_t local_row = 0; local_row < num_rows; ++local_row) {
        const bool is_split = has_split && local_row == num_whole_rows;
        const uint32_t row = is_split ? split_row : start_row + local_row;
        const TopkSegmentBounds& segment = is_split ? split : whole;
        const uint32_t tail_chunk_bytes = segment.tail_elements * element_bytes;
        if (segment.empty) {
            // Nothing valid in this half: hand the compute one chunk of -inf so its survivors lose the merge.
            push_neginf_chunk<tiles_per_chunk, tile_bytes>(input_cb);
            continue;
        }
        for (uint32_t chunk = 0; chunk < segment.num_chunks; ++chunk) {
            const uint32_t row_chunk = segment.first_chunk + chunk;
            const uint32_t active_chunk_bytes = (chunk + 1 == segment.num_chunks) ? tail_chunk_bytes : chunk_bytes;
            input_cb.reserve_back(tiles_per_chunk);
            for (uint32_t tile = 0; tile < tiles_per_chunk; ++tile) {
                const uint32_t tile_offset = tile * tile_bytes;
                const uint32_t read_bytes =
                    tile_offset < active_chunk_bytes
                        ? (active_chunk_bytes - tile_offset < tile_bytes ? active_chunk_bytes - tile_offset
                                                                         : tile_bytes)
                        : 0;
                if (read_bytes != 0) {
                    noc.async_read(
                        input,
                        input_cb,
                        read_bytes,
                        {.page_id = row, .offset_bytes = row_chunk * chunk_bytes + tile_offset},
                        {.offset_bytes = tile_offset});
                }
            }
            noc.async_read_barrier();
            input_cb.push_back(tiles_per_chunk);
        }
    }
}
