// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "indexer_ring_schedule.hpp"

namespace indexer_schedule {

// The classic factory's kv_len_tensor path deals the bands strided over the cores (as the ring lanes do):
// lane = block + col * num_blocks, and the lane's i-th band is lane + i * lanes. Every core then runs the
// same runtime band count, which keeps both multicast rendezvous uniform while the work scales with the
// valid prefix. Each band's arithmetic is unchanged, so the scores equal the contiguous split's.
#ifdef INDEXER_SCORE_STRIDED_BANDS
inline constexpr bool strided_bands = true;
#else
inline constexpr bool strided_bands = false;
#endif

struct CoreSchedule {
    uint32_t row;
    uint32_t col;
    uint32_t block;
    uint32_t row_group;
    uint32_t band_start;   // contiguous band offset, or ring / strided lane identity
    uint32_t band_count;   // bands within the capacity
    uint32_t band_stride;  // absolute band step between this core's bands (lanes when strided, else 1)
};

// Bands per core of the strided deal for a valid prefix of kv_len_tiles, the same on every core. At least 1,
// so the first-band q/w multicast still runs when nothing is valid.
inline constexpr uint32_t strided_band_iters(uint32_t kv_len_tiles, uint32_t tiles_per_unit, uint32_t lanes) {
    const uint32_t valid_bands = (kv_len_tiles + tiles_per_unit - 1) / tiles_per_unit;
    const uint32_t iters = (valid_bands + lanes - 1) / lanes;
    return iters > 0 ? iters : 1;
}

// Shared core identity layout. Unfused work retains the two-level contiguous
// block/column split (strided under INDEXER_SCORE_STRIDED_BANDS); fused work retains the ring-arrival lane
// distribution.
template <bool Ring>
inline constexpr CoreSchedule for_core(
    uint32_t core_id, uint32_t group_rows, const indexer_ring_schedule::Geometry& geometry) {
    const uint32_t row = core_id / geometry.cols;
    const uint32_t col = core_id % geometry.cols;
    const uint32_t block = row / group_rows;
    uint32_t start = 0, count = 0, stride = 1;
    if constexpr (Ring) {
        start = block + col * geometry.num_blocks;
        count = indexer_ring_schedule::band_count(geometry, start);
    } else if constexpr (strided_bands) {
        const uint32_t lanes = geometry.num_blocks * geometry.cols;
        start = block + col * geometry.num_blocks;
        count = start < geometry.units_per_shard ? (geometry.units_per_shard - start + lanes - 1) / lanes : 0;
        stride = lanes;
    } else {
        const uint32_t per_block = geometry.units_per_shard / geometry.num_blocks;
        const uint32_t extra_blocks = geometry.units_per_shard % geometry.num_blocks;
        const uint32_t block_start = block * per_block + (block < extra_blocks ? block : extra_blocks);
        const uint32_t block_size = per_block + (block < extra_blocks);
        const uint32_t per_col = block_size / geometry.cols;
        const uint32_t extra_cols = block_size % geometry.cols;
        start = block_start + col * per_col + (col < extra_cols ? col : extra_cols);
        count = per_col + (col < extra_cols);
    }
    return {row, col, block, row % group_rows, start, count, stride};
}
}  // namespace indexer_schedule
