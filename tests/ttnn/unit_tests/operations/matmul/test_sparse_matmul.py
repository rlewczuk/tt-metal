# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import itertools
import math

from loguru import logger
import pytest
import random
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_numeric_metrics


@pytest.mark.parametrize("mkn", [(16, 128, 512)])
@pytest.mark.parametrize("num_experts", [8, 32])
@pytest.mark.parametrize("num_batches", [(1, 4)])
@pytest.mark.parametrize("tile_h", [16])
@pytest.mark.parametrize("tile_w", [32])
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat8_b])
@pytest.mark.parametrize("core_grid", [(4, 4)])
def test_sparse_matmul_with_nnz(device, mkn, num_experts, num_batches, tile_h, tile_w, in1_dtype, core_grid):
    torch.manual_seed(0)
    m, k, n = mkn
    b, s = num_batches
    in0 = torch.randn((b, s, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)

    sparsity_shape = (b, s, 1, num_experts)
    sparsity = torch.rand(sparsity_shape)

    # Mark some as 0 to test the sparsity
    sparsity[(sparsity == 0)] = 0.1  # First make sure there are no zeros
    number_of_zeros = random.randint(0, sparsity.numel() - 1)
    zero_indices = torch.randperm(sparsity.numel())[:number_of_zeros]
    sparsity.view(-1)[zero_indices] = 0.0

    sparsity = sparsity.to(dtype=torch.bfloat16)

    nnz = int((sparsity != 0).sum().item())
    logger.info(f"nnz: {nnz}")

    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((tile_h, 32)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((32, tile_w)),
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    sparsity_t = ttnn.from_torch(
        sparsity,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    core_x, core_y = core_grid
    output_tile = ttnn.Tile([tile_h, tile_w])
    output_t = ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        nnz=nnz,
        is_input_a_sparse=False,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=output_tile,
        program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=m // tile_h,
            per_core_N=int(math.ceil(n / tile_w)) // (core_x * core_y),
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        ),
    )

    output_tensor = ttnn.to_torch(output_t)

    # Compute matmul using torch for each batch and check the results
    for b_i, s_i, e_i in itertools.product(range(b), range(s), range(num_experts)):
        if sparsity[b_i, s_i, 0, e_i] == 0.0:
            continue
        in0_batch = in0[b_i, s_i, :, :]
        in1_batch = in1[0, e_i, :, :]
        pt_out = torch.matmul(in0_batch, in1_batch)

        # Compare with output tensor
        assert_numeric_metrics(
            pt_out,
            output_tensor[b_i, s_i, 0, e_i, :, :],
            atol=0.01 * k,
            rtol=10.188 * k,
            frobenius_threshold=0.001 * k,
            pcc_threshold=0.999,
        )


@pytest.mark.parametrize("mkn", [(16, 128, 512)])
@pytest.mark.parametrize("num_experts", [8])
@pytest.mark.parametrize("num_batches", [(1, 4)])
@pytest.mark.parametrize("tile_h", [16])
@pytest.mark.parametrize("tile_w", [32])
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat8_b])
@pytest.mark.parametrize("core_grid", [(4, 4)])
def test_sparse_matmul_without_nnz(device, mkn, num_experts, num_batches, tile_h, tile_w, in1_dtype, core_grid):
    torch.manual_seed(0)
    m, k, n = mkn
    b, s = num_batches
    in0 = torch.randn((b, s, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)

    sparsity_shape = (b, s, 1, num_experts)
    sparsity = torch.rand(sparsity_shape)

    # Mark some as 0 to test the sparsity
    sparsity[(sparsity == 0)] = 0.1  # First make sure there are no zeros
    number_of_zeros = torch.randint(0, sparsity.numel(), ()).item()
    zero_indices = torch.randperm(sparsity.numel())[:number_of_zeros]
    sparsity.view(-1)[zero_indices] = 0.0

    sparsity = sparsity.to(dtype=torch.bfloat16)

    nnz = int((sparsity != 0).sum().item())
    logger.info(f"nnz: {nnz}")

    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((tile_h, 32)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((32, tile_w)),
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    sparsity_t = ttnn.from_torch(
        sparsity,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    core_x, core_y = core_grid
    output_tile = ttnn.Tile([tile_h, tile_w])
    output_t = ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=output_tile,
        program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=m // tile_h,
            per_core_N=int(math.ceil(n / tile_w)) // (core_x * core_y),
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        ),
    )

    output_tensor = ttnn.to_torch(output_t)

    # Compute matmul using torch for each batch and check the results
    for b_i, s_i, e_i in itertools.product(range(b), range(s), range(num_experts)):
        if sparsity[b_i, s_i, 0, e_i] == 0.0:
            continue
        in0_batch = in0[b_i, s_i, :, :]
        in1_batch = in1[0, e_i, :, :]
        pt_out = torch.matmul(in0_batch, in1_batch)

        # Compare with output tensor
        if in1_dtype == ttnn.bfloat8_b:
            assert_numeric_metrics(
                pt_out,
                output_tensor[b_i, s_i, 0, e_i, :, :],
                atol=0.008 * k,
                rtol=6.313 * k,
                frobenius_threshold=0.001 * k,
                pcc_threshold=0.999,
                check_ulp=False,
            )
        else:
            assert_numeric_metrics(
                pt_out,
                output_tensor[b_i, s_i, 0, e_i, :, :],
                atol=0.01 * k,
                rtol=10.188 * k,
                frobenius_threshold=0.001 * k,
                pcc_threshold=0.999,
                check_ulp=False,
            )


@pytest.mark.parametrize("mkn", [(16, 128, 512)])
@pytest.mark.parametrize("num_experts", [(1, 32), (1, 128)])
@pytest.mark.parametrize("tile_h", [16])
@pytest.mark.parametrize("tile_w", [32])
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat8_b])
@pytest.mark.parametrize("core_grid", [(4, 4)])
def test_batched_sparse_matmul_with_nnz(device, mkn, num_experts, tile_h, tile_w, in1_dtype, core_grid):
    torch.manual_seed(0)
    m, k, n = mkn
    b, s = num_experts
    in0 = torch.randn((b, s, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((b, s, k, n), dtype=torch.bfloat16)

    sparsity_shape = (1, 1, b, s)
    sparsity = torch.rand(sparsity_shape)

    # Mark some as 0 to test the sparsity
    sparsity[(sparsity == 0)] = 0.1  # First make sure there are no zeros
    number_of_zeros = random.randint(0, sparsity.numel() - 1)
    zero_indices = torch.randperm(sparsity.numel())[:number_of_zeros]
    sparsity.view(-1)[zero_indices] = 0.0

    sparsity = sparsity.to(dtype=torch.bfloat16)

    nnz = int((sparsity != 0).sum().item())
    logger.info(f"nnz: {nnz}")

    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((tile_h, 32)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((32, tile_w)),
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    sparsity_t = ttnn.from_torch(
        sparsity,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    core_x, core_y = core_grid
    output_tile = ttnn.Tile([tile_h, tile_w])
    output_t = ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        nnz=nnz,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=output_tile,
        is_input_a_sparse=True,
        is_input_b_sparse=True,
        program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=m // tile_h,
            per_core_N=int(math.ceil(n / tile_w)) // (core_x * core_y),
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        ),
    )

    output_tensor = ttnn.to_torch(output_t)

    # Compute matmul using torch for each batch and check the results
    for b_i, s_i in itertools.product(range(b), range(s)):
        if sparsity[0, 0, b_i, s_i] == 0.0:
            continue
        in0_batch = in0[b_i, s_i, :, :]
        in1_batch = in1[b_i, s_i, :, :]
        pt_out = torch.matmul(in0_batch, in1_batch)

        # Compare with output tensor
        assert_numeric_metrics(
            pt_out,
            output_tensor[b_i, s_i, :, :],
            atol=0.01 * k,
            rtol=21.25 * k,
            frobenius_threshold=0.001 * k,
            pcc_threshold=0.999,
            check_ulp=False,
        )


@pytest.mark.parametrize("mkn", [(16, 128, 512)])
@pytest.mark.parametrize("num_experts", [(1, 32), (1, 128)])
@pytest.mark.parametrize("tile_h", [16])
@pytest.mark.parametrize("tile_w", [32])
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat8_b])
@pytest.mark.parametrize("core_grid", [(4, 4)])
def test_batched_sparse_matmul_without_nnz(device, mkn, num_experts, tile_h, tile_w, in1_dtype, core_grid):
    torch.manual_seed(0)
    m, k, n = mkn
    b, s = num_experts
    in0 = torch.randn((b, s, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((b, s, k, n), dtype=torch.bfloat16)

    sparsity_shape = (1, 1, b, s)
    sparsity = torch.rand(sparsity_shape)

    # Mark some as 0 to test the sparsity
    sparsity[(sparsity == 0)] = 0.1  # First make sure there are no zeros
    number_of_zeros = random.randint(0, sparsity.numel() - 1)
    zero_indices = torch.randperm(sparsity.numel())[:number_of_zeros]
    sparsity.view(-1)[zero_indices] = 0.0

    sparsity = sparsity.to(dtype=torch.bfloat16)

    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((tile_h, 32)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((32, tile_w)),
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    sparsity_t = ttnn.from_torch(
        sparsity,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    core_x, core_y = core_grid
    output_tile = ttnn.Tile([tile_h, tile_w])
    output_t = ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=output_tile,
        is_input_a_sparse=True,
        is_input_b_sparse=True,
        program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=m // tile_h,
            per_core_N=int(math.ceil(n / tile_w)) // (core_x * core_y),
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        ),
    )

    output_tensor = ttnn.to_torch(output_t)

    # Compute matmul using torch for each batch and check the results
    for b_i, s_i in itertools.product(range(b), range(s)):
        if sparsity[0, 0, b_i, s_i] == 0.0:
            continue
        in0_batch = in0[b_i, s_i, :, :]
        in1_batch = in1[b_i, s_i, :, :]
        pt_out = torch.matmul(in0_batch, in1_batch)

        # Compare with output tensor
        assert_numeric_metrics(
            pt_out,
            output_tensor[b_i, s_i, :, :],
            atol=0.01 * k,
            rtol=25.875 * k,
            frobenius_threshold=0.001 * k,
            pcc_threshold=0.999,
            check_ulp=False,
        )


@pytest.mark.parametrize("mkn", [(16, 128, 512)])
@pytest.mark.parametrize("num_experts", [8, 32])
@pytest.mark.parametrize("num_batches", [4])
@pytest.mark.parametrize("tile_h", [16])
@pytest.mark.parametrize("tile_w", [32])
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat8_b])
@pytest.mark.parametrize("core_grid", [(4, 4)])
def test_sparse_matmul_inputA_with_nnz(device, mkn, num_experts, num_batches, tile_h, tile_w, in1_dtype, core_grid):
    torch.manual_seed(0)
    m, k, n = mkn
    b = num_batches
    in0 = torch.randn((b, num_experts, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)

    sparsity_shape = (1, 1, b, num_experts)
    sparsity = torch.rand(sparsity_shape)

    # Mark some as 0 to test the sparsity
    sparsity[(sparsity == 0)] = 0.1  # First make sure there are no zeros
    number_of_zeros = random.randint(0, sparsity.numel() - 1)
    zero_indices = torch.randperm(sparsity.numel())[:number_of_zeros]
    sparsity.view(-1)[zero_indices] = 0.0

    sparsity = sparsity.to(dtype=torch.bfloat16)

    nnz = int((sparsity != 0).sum().item())
    logger.info(f"nnz: {nnz}")

    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((tile_h, 32)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((32, tile_w)),
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    sparsity_t = ttnn.from_torch(
        sparsity,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    core_x, core_y = core_grid
    output_tile = ttnn.Tile([tile_h, tile_w])
    output_t = ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        nnz=nnz,
        is_input_a_sparse=True,
        is_input_b_sparse=False,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=output_tile,
        program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=m // tile_h,
            per_core_N=int(math.ceil(n / tile_w)) // (core_x * core_y),
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        ),
    )

    output_tensor = ttnn.to_torch(output_t)
    logger.info(f"output_tensor.shape: {output_tensor.shape}")

    # Compute matmul using torch for each batch and check the results
    for b_i, e_i in itertools.product(range(b), range(num_experts)):
        if sparsity[0, 0, b_i, e_i] == 0.0:
            continue
        in0_batch = in0[b_i, e_i, :, :]
        in1_batch = in1[0, e_i, :, :]
        pt_out = torch.matmul(in0_batch, in1_batch)

        # Compare with output tensor
        assert_numeric_metrics(
            pt_out,
            output_tensor[b_i, e_i, :, :],
            atol=0.012 * k,
            rtol=22.25 * k,
            frobenius_threshold=0.001 * k,
            pcc_threshold=0.999,
            check_ulp=False,
        )


@pytest.mark.parametrize("mkn", [(16, 128, 512)])
@pytest.mark.parametrize("num_experts", [8, 32])
@pytest.mark.parametrize("num_batches", [4])
@pytest.mark.parametrize("tile_h", [16])
@pytest.mark.parametrize("tile_w", [32])
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat8_b])
@pytest.mark.parametrize("core_grid", [(4, 4)])
def test_sparse_matmul_inputA_without_nnz(device, mkn, num_experts, num_batches, tile_h, tile_w, in1_dtype, core_grid):
    torch.manual_seed(0)
    m, k, n = mkn
    b = num_batches
    in0 = torch.randn((b, num_experts, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)

    sparsity_shape = (1, 1, b, num_experts)
    sparsity = torch.rand(sparsity_shape)

    # Mark some as 0 to test the sparsity
    sparsity[(sparsity == 0)] = 0.1  # First make sure there are no zeros
    number_of_zeros = random.randint(0, sparsity.numel() - 1)
    zero_indices = torch.randperm(sparsity.numel())[:number_of_zeros]
    sparsity.view(-1)[zero_indices] = 0.0

    sparsity = sparsity.to(dtype=torch.bfloat16)

    in0_t = ttnn.from_torch(
        in0,
        tile=ttnn.Tile((tile_h, 32)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    in1_t = ttnn.from_torch(
        in1,
        tile=ttnn.Tile((32, tile_w)),
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    sparsity_t = ttnn.from_torch(
        sparsity,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    core_x, core_y = core_grid
    output_tile = ttnn.Tile([tile_h, tile_w])
    output_t = ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        is_input_a_sparse=True,
        is_input_b_sparse=False,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=output_tile,
        program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=1,
            per_core_M=m // tile_h,
            per_core_N=int(math.ceil(n / tile_w)) // (core_x * core_y),
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        ),
    )

    output_tensor = ttnn.to_torch(output_t)
    logger.info(f"output_tensor.shape: {output_tensor.shape}")

    # Compute matmul using torch for each batch and check the results
    for b_i, e_i in itertools.product(range(b), range(num_experts)):
        if sparsity[0, 0, b_i, e_i] == 0.0:
            continue
        in0_batch = in0[b_i, e_i, :, :]
        in1_batch = in1[0, e_i, :, :]
        pt_out = torch.matmul(in0_batch, in1_batch)

        # Compare with output tensor
        assert_numeric_metrics(
            pt_out,
            output_tensor[b_i, e_i, :, :],
            atol=0.01 * k,
            rtol=22.25 * k,
            frobenius_threshold=0.001 * k,
            pcc_threshold=0.999,
            check_ulp=False,
        )


def _make_sparse_inputs(device, b=1, s=4, m=32, k=128, n=512, num_experts=8, tile_h=32, tile_w=32):
    torch.manual_seed(0)
    in0 = ttnn.from_torch(
        torch.randn((b, s, m, k), dtype=torch.bfloat16),
        tile=ttnn.Tile((tile_h, 32)),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    in1 = ttnn.from_torch(
        torch.randn((1, num_experts, k, n), dtype=torch.bfloat16),
        tile=ttnn.Tile((32, tile_w)),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    sparsity = ttnn.from_torch(
        torch.ones((b, s, 1, num_experts), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    nnz = b * s * num_experts
    core_x, core_y = 4, 4
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=m // tile_h,
        per_core_N=int(math.ceil(n / tile_w)) // (core_x * core_y),
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    return in0, in1, sparsity, nnz, program_config, (m, k, n, num_experts, tile_h, tile_w)


def test_sparse_matmul_requires_at_least_one_sparse_flag(device, expect_error):
    """At least one of is_input_a_sparse / is_input_b_sparse must be true."""
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    _, _, _, _, tile_h, tile_w = dims

    with expect_error(
        RuntimeError,
        "sparse_matmul requires at least one of is_input_a_sparse or is_input_b_sparse to be true",
    ):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=pc,
        )


def test_sparse_matmul_volume_must_match_batch_length(device, expect_error):
    """sparsity logical_volume must equal product of all batch dimensions."""
    in0, in1, _, nnz, pc, dims = _make_sparse_inputs(device)
    _, _, _, num_experts, tile_h, tile_w = dims

    wrong_sparsity = ttnn.from_torch(
        torch.ones((1, 2, 1, num_experts), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    with expect_error(RuntimeError, "sparsity logical_volume"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=wrong_sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=pc,
        )


def test_sparse_matmul_inputA_wrong_layout(device, expect_error):
    """Input tensor A must be TILE layout, ROW_MAJOR must be rejected."""
    _, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    m, k, _, _, tile_h, tile_w = dims

    in0_row_major = ttnn.from_torch(
        torch.randn((1, 4, m, k), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "Input tensor A must be TILE layout"):
        ttnn.sparse_matmul(
            in0_row_major,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=pc,
        )


def test_sparse_matmul_inputB_wrong_layout(device, expect_error):
    """Input tensor B must be TILE layout, ROW_MAJOR must be rejected."""
    in0, _, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    _, k, n, num_experts, tile_h, tile_w = dims

    in1_row_major = ttnn.from_torch(
        torch.randn((1, num_experts, k, n), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "Input tensor B must be TILE layout"):
        ttnn.sparse_matmul(
            in0,
            in1_row_major,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=pc,
        )


def test_sparse_matmul_inputA_wrong_dtype(device, expect_error):
    """Input tensor A must be floating point, integer types must be rejected."""
    _, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    m, k, _, _, tile_h, tile_w = dims

    in0_int = ttnn.from_torch(
        torch.ones((1, 4, m, k), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "Input tensor A must be a floating point type"):
        ttnn.sparse_matmul(
            in0_int,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=pc,
        )


def test_sparse_matmul_inputB_wrong_dtype(device, expect_error):
    """Input tensor B must be floating point, integer types must be rejected."""
    in0, _, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    _, k, n, num_experts, tile_h, tile_w = dims

    in1_int = ttnn.from_torch(
        torch.ones((1, num_experts, k, n), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "Input tensor B must be a floating point type"):
        ttnn.sparse_matmul(
            in0,
            in1_int,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=pc,
        )


def test_sparse_matmul_sparsity_wrong_layout(device, expect_error):
    """Sparsity tensor must be ROW_MAJOR, TILE layout must be rejected."""
    in0, in1, _, nnz, pc, dims = _make_sparse_inputs(device)
    _, _, _, _, tile_h, tile_w = dims

    sparsity_tile = ttnn.from_torch(
        torch.ones((1, 4, 32, 32), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "Sparsity tensor must be ROW_MAJOR layout"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity_tile,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=pc,
        )


def test_sparse_matmul_rejects_same_volume_wrong_compact_shape(device, expect_error):
    """Compact detection must validate geometry, not only logical volume."""
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    m, _, n, _, tile_h, tile_w = dims
    wrong_geometry = ttnn.from_torch(
        torch.zeros((1, nnz // 2, m * 2, n), dtype=torch.bfloat16),
        tile=ttnn.Tile([tile_h, tile_w]),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    with expect_error(RuntimeError, "Optional output tensor shape"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=pc,
            dtype=ttnn.bfloat16,
            optional_output_tensor=wrong_geometry,
        )


def test_sparse_matmul_rejects_compact_optional_output_without_nnz(device, expect_error):
    """Without nnz, an optional output must use the expanded sparse layout."""
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    m, _, n, _, tile_h, tile_w = dims
    compact_output = ttnn.from_torch(
        torch.zeros((1, nnz, m, n), dtype=torch.bfloat16),
        tile=ttnn.Tile([tile_h, tile_w]),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    with expect_error(RuntimeError, "when nnz is not provided"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=pc,
            dtype=ttnn.bfloat16,
            optional_output_tensor=compact_output,
        )


def test_sparse_matmul_compact_optional_output(device):
    """Compact output packs active pairs; expanded output preserves sparse positions."""
    torch.manual_seed(0)
    num_blocks, num_experts = 4, 8
    m, k, n = 32, 128, 192
    compact_sentinel = 99.0
    cached_sentinel = 98.0
    expanded_sentinel = 97.0
    expert_for_block = [3, 1, 7, 2]
    in0_torch = torch.randn((1, num_blocks, m, k), dtype=torch.bfloat16)
    in1_torch = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)
    sparsity_torch = torch.zeros((1, 1, num_blocks, num_experts), dtype=torch.bfloat16)
    for block, expert in enumerate(expert_for_block):
        sparsity_torch[0, 0, block, expert] = 1

    in0 = ttnn.from_torch(in0_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    in1 = ttnn.from_torch(in1_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    sparsity = ttnn.from_torch(
        sparsity_torch,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    compact_output = ttnn.from_torch(
        torch.full((1, num_blocks, m, n), compact_sentinel, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    compact_output_cached = ttnn.from_torch(
        torch.full((1, num_blocks, m, n), cached_sentinel, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    expanded_output = ttnn.from_torch(
        torch.full((1, num_blocks, 1, num_experts, m, n), expanded_sentinel, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(6, 1),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=1,
        per_core_N=1,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )

    output = ttnn.sparse_matmul(
        in0,
        in1,
        sparsity=sparsity,
        nnz=num_blocks,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=program_config,
        dtype=ttnn.bfloat16,
        optional_output_tensor=compact_output,
    )
    cache_entries_after_first = device.num_program_cache_entries()
    cached_output = ttnn.sparse_matmul(
        in0,
        in1,
        sparsity=sparsity,
        nnz=num_blocks,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=program_config,
        dtype=ttnn.bfloat16,
        optional_output_tensor=compact_output_cached,
    )
    cache_entries_after_second = device.num_program_cache_entries()
    assert cache_entries_after_second == cache_entries_after_first, "compact output should reuse the cached program"

    output_torch = ttnn.to_torch(output).float()
    cached_output_torch = ttnn.to_torch(cached_output).float()
    reference = torch.stack(
        [in0_torch[0, block].float() @ in1_torch[0, expert].float() for block, expert in enumerate(expert_for_block)]
    ).unsqueeze(0)

    expanded = ttnn.sparse_matmul(
        in0,
        in1,
        sparsity=sparsity,
        nnz=num_blocks,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=program_config,
        dtype=ttnn.bfloat16,
        optional_output_tensor=expanded_output,
    )
    expanded_torch = ttnn.to_torch(expanded).float()
    expanded_reference = torch.zeros((1, num_blocks, 1, num_experts, m, n))
    for block, expert in enumerate(expert_for_block):
        expanded_reference[0, block, 0, expert] = reference[0, block]

    # Compact output skips the pre-zero fill, so the writer must have covered every element;
    # the expanded output's sentinel must instead be cleared by the zero-fill.
    assert not (output_torch == compact_sentinel).any()
    assert not (cached_output_torch == cached_sentinel).any()
    assert not (expanded_torch == expanded_sentinel).any()
    torch.testing.assert_close(output_torch, reference, rtol=0.1, atol=1.5)
    torch.testing.assert_close(cached_output_torch, reference, rtol=0.1, atol=1.5)
    torch.testing.assert_close(expanded_torch, expanded_reference, rtol=0.1, atol=1.5)


def test_sparse_matmul_rejects_optional_output_tile_mismatch(device, expect_error):
    """The writer pages the output with the input-derived tile, so any other tile is rejected."""
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    m, _, n, _, _, _ = dims
    mismatched_tile_output = ttnn.from_torch(
        torch.zeros((1, nnz, m, n), dtype=torch.bfloat16),
        tile=ttnn.Tile([16, 32]),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    with expect_error(RuntimeError, "must equal to the in0 tile height"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=pc,
            dtype=ttnn.bfloat16,
            optional_output_tensor=mismatched_tile_output,
        )


def test_sparse_matmul_compact_shape_coincides_with_expanded(device):
    """Both-inputs-sparse with every entry active: compact [1, E, M, N] equals the expanded
    shape, so the output is classified compact (zero-fill skipped) — benign under the
    exact-nnz contract because no batch is skipped and the writer covers every element."""
    torch.manual_seed(0)
    num_experts = 8
    m, k, n = 32, 128, 192
    sentinel = 96.0
    in0_torch = torch.randn((1, num_experts, m, k), dtype=torch.bfloat16)
    in1_torch = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)
    sparsity_torch = torch.ones((1, 1, 1, num_experts), dtype=torch.bfloat16)

    in0 = ttnn.from_torch(in0_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    in1 = ttnn.from_torch(in1_torch, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    sparsity = ttnn.from_torch(
        sparsity_torch,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    output_tensor = ttnn.from_torch(
        torch.full((1, num_experts, m, n), sentinel, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    program_config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(6, 1),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=1,
        per_core_N=1,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )

    output = ttnn.sparse_matmul(
        in0,
        in1,
        sparsity=sparsity,
        nnz=num_experts,
        is_input_a_sparse=True,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=program_config,
        dtype=ttnn.bfloat16,
        optional_output_tensor=output_tensor,
    )

    output_torch = ttnn.to_torch(output).float()
    reference = torch.stack([in0_torch[0, e].float() @ in1_torch[0, e].float() for e in range(num_experts)]).unsqueeze(
        0
    )
    assert not (output_torch == sentinel).any()
    torch.testing.assert_close(output_torch, reference, rtol=0.1, atol=1.5)


def test_sparse_matmul_rejects_indivisible_subblock(device, expect_error):
    """out_subblock_w must divide out_block_w, otherwise in1_num_subblocks is 0 and mcast_in0 deadlocks."""
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    _, _, _, _, tile_h, tile_w = dims

    bad_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
        in0_block_w=pc.in0_block_w,
        out_subblock_h=pc.out_subblock_h,
        out_subblock_w=4,
        out_block_h=pc.out_block_h,
        out_block_w=1,
        per_core_M=pc.per_core_M,
        per_core_N=pc.per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    with expect_error(RuntimeError, "must be divisible by out_subblock_w"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=bad_pc,
        )


def test_sparse_matmul_wide_subblock(device):
    """Positive counterpart to test_sparse_matmul_rejects_indivisible_subblock.

    A config with out_subblock_w = out_block_w > 1 is newly legal (Part B) and must
    actually run and be numerically correct. Choose shapes so per_core_N is a multiple
    of out_subblock_w:
        n = 1024, tile_w = 32  -> Nt = ceil(1024/32) = 32
        core grid 4x4 = 16 cores -> per_core_N = 32 // 16 = 2
        out_subblock_w = out_block_w = 2  ->  per_core_N (2) % out_block_w (2) == 0
                                              out_block_w (2) % out_subblock_w (2) == 0
    so in1_num_subblocks = out_block_w / out_subblock_w = 1 (non-zero, no deadlock).
    """
    in0, in1, sparsity, nnz, _pc, dims = _make_sparse_inputs(device, n=1024)
    m, k, n, num_experts, tile_h, tile_w = dims

    core_x, core_y = 4, 4
    per_core_N = int(math.ceil(n / tile_w)) // (core_x * core_y)
    assert per_core_N == 2, f"expected per_core_N=2, got {per_core_N}"
    out_subblock_w = 2
    assert per_core_N % out_subblock_w == 0

    wide_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(core_x, core_y),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=out_subblock_w,
        out_block_h=1,
        out_block_w=out_subblock_w,
        per_core_M=m // tile_h,
        per_core_N=per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )

    output_t = ttnn.sparse_matmul(
        in0,
        in1,
        sparsity=sparsity,
        nnz=nnz,
        is_input_a_sparse=False,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_tile=ttnn.Tile([tile_h, tile_w]),
        program_config=wide_pc,
    )
    output_tensor = ttnn.to_torch(output_t)

    # Reference from the actual (dequantized) device inputs; sparsity is all-ones.
    in0_ref = ttnn.to_torch(in0).float()
    in1_ref = ttnn.to_torch(in1).float()
    b, s = in0_ref.shape[0], in0_ref.shape[1]
    for b_i, s_i, e_i in itertools.product(range(b), range(s), range(num_experts)):
        pt_out = torch.matmul(in0_ref[b_i, s_i, :, :], in1_ref[0, e_i, :, :])
        assert_numeric_metrics(
            pt_out,
            output_tensor[b_i, s_i, 0, e_i, :, :],
            atol=0.008 * k,
            rtol=6.313 * k,
            frobenius_threshold=0.001 * k,
            pcc_threshold=0.999,
            check_ulp=False,
        )


def test_sparse_matmul_rejects_zero_out_block_w(device, expect_error):
    """out_block_w must be non-zero.

    A zero width satisfies out_block_w % out_subblock_w == 0, so without an explicit
    non-zero check it reaches per_core_N % out_block_w and faults the host with a
    divide-by-zero instead of raising the guard's TT_FATAL.
    """
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    _, _, _, _, tile_h, tile_w = dims

    bad_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
        in0_block_w=pc.in0_block_w,
        out_subblock_h=pc.out_subblock_h,
        out_subblock_w=pc.out_subblock_w,
        out_block_h=pc.out_block_h,
        out_block_w=0,
        per_core_M=pc.per_core_M,
        per_core_N=pc.per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    with expect_error(RuntimeError, "out_block_w and out_block_h must be non-zero"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=bad_pc,
        )


@pytest.mark.parametrize("zero_field", ["in0_block_w", "per_core_M", "per_core_N"])
def test_sparse_matmul_rejects_zero_block_dims(device, expect_error, zero_field):
    # The factory divides Kt by in0_block_w and Mt / Nt by per_core_M / per_core_N.
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    _, _, _, _, tile_h, tile_w = dims

    fields = dict(
        in0_block_w=pc.in0_block_w,
        per_core_M=pc.per_core_M,
        per_core_N=pc.per_core_N,
    )
    fields[zero_field] = 0
    bad_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
        out_subblock_h=pc.out_subblock_h,
        out_subblock_w=pc.out_subblock_w,
        out_block_h=pc.out_block_h,
        out_block_w=pc.out_block_w,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
        **fields,
    )
    with expect_error(RuntimeError, r"in0_block_w \(\d+\), per_core_M \(\d+\) and per_core_N \(\d+\) must be non-zero"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=bad_pc,
        )


def test_sparse_matmul_rejects_per_core_M_above_Mt(device, expect_error):
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device, m=96)
    _, _, _, _, tile_h, tile_w = dims

    bad_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
        in0_block_w=pc.in0_block_w,
        out_subblock_h=pc.out_subblock_h,
        out_subblock_w=pc.out_subblock_w,
        out_block_h=4,
        out_block_w=pc.out_block_w,
        per_core_M=4,
        per_core_N=pc.per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    with expect_error(RuntimeError, "requires per_core_M"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=bad_pc,
        )


def test_sparse_matmul_rejects_indivisible_per_core_M(device, expect_error):
    """per_core_M must be divisible by out_block_h.

    The program factory computes in0_num_blocks_y = per_core_M / out_block_h, so a
    non-divisible height is silently truncated and leaves output rows uncomputed.
    """
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device, m=64)
    _, _, _, _, tile_h, tile_w = dims

    # per_core_M = 64 // 32 = 2, which is not divisible by out_block_h = 3.
    bad_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
        in0_block_w=pc.in0_block_w,
        out_subblock_h=1,
        out_subblock_w=pc.out_subblock_w,
        out_block_h=3,
        out_block_w=pc.out_block_w,
        per_core_M=pc.per_core_M,
        per_core_N=pc.per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    with expect_error(RuntimeError, "must be divisible by out_block_h"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=bad_pc,
        )


def test_sparse_matmul_rejects_per_core_M_below_Mt(device, expect_error):
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device, m=64)
    _, _, _, _, tile_h, tile_w = dims

    bad_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
        in0_block_w=pc.in0_block_w,
        out_subblock_h=pc.out_subblock_h,
        out_subblock_w=pc.out_subblock_w,
        out_block_h=pc.out_block_h,
        out_block_w=pc.out_block_w,
        per_core_M=1,
        per_core_N=pc.per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    with expect_error(RuntimeError, "requires num_blocks_y == 1"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_tile=ttnn.Tile([tile_h, tile_w]),
            program_config=bad_pc,
        )


@pytest.mark.parametrize(
    "fp32_dest_acc_en, packer_l1_acc, dtype",
    [
        (True, False, ttnn.bfloat16),
        (False, True, ttnn.bfloat8_b),
    ],
)
def test_sparse_matmul_interm0_format_tile_size(device, fp32_dest_acc_en, packer_l1_acc, dtype):
    """interm0 CB must be sized from interm0_data_format, not the output dtype.

    fp32 dest acc packs Float32 tiles into interm0 while bf16 output is half that size.
    packer L1 acc packs Float16_b while bfp8 output is smaller. Kt/in0_block_w > 1 so
    the compute kernel spills through cb_intermed0.
    """
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    _, k, _, num_experts, tile_h, tile_w = dims
    assert (k // 32) // pc.in0_block_w > 1, "Regression setup must exercise an interm0 spill"

    output_t = ttnn.sparse_matmul(
        in0,
        in1,
        sparsity=sparsity,
        nnz=nnz,
        is_input_a_sparse=False,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=dtype,
        output_tile=ttnn.Tile([tile_h, tile_w]),
        program_config=pc,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest_acc_en,
            packer_l1_acc=packer_l1_acc,
        ),
    )
    output_tensor = ttnn.to_torch(output_t)
    in0_ref = ttnn.to_torch(in0).float()
    in1_ref = ttnn.to_torch(in1).float()
    b, s = in0_ref.shape[0], in0_ref.shape[1]
    for b_i, s_i, e_i in itertools.product(range(b), range(s), range(num_experts)):
        pt_out = torch.matmul(in0_ref[b_i, s_i, :, :], in1_ref[0, e_i, :, :])
        assert_numeric_metrics(
            pt_out,
            output_tensor[b_i, s_i, 0, e_i, :, :],
            atol=0.008 * k,
            rtol=6.313 * k,
            frobenius_threshold=0.001 * k,
            pcc_threshold=0.999,
            check_ulp=False,
        )


@pytest.mark.parametrize(
    "fp32_dest_acc_en, packer_l1_acc, dtype",
    [
        (True, False, ttnn.bfloat16),
        (False, True, ttnn.bfloat8_b),
    ],
)
def test_quasar_sparse_matmul_interm0_format_tile_size(device, fp32_dest_acc_en, packer_l1_acc, dtype):
    """Quasar interm0 CB must be sized from interm0_data_format, not the output dtype."""
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("Quasar-only API")
    qsr = ttnn.experimental.quasar
    in0, in1, sparsity, nnz, pc, dims = _make_sparse_inputs(device)
    _, k, _, num_experts, tile_h, tile_w = dims
    assert (k // 32) // pc.in0_block_w > 1, "Regression setup must exercise an interm0 spill"

    qsr_pc = qsr.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=pc.compute_with_storage_grid_size,
        in0_block_w=pc.in0_block_w,
        out_subblock_h=pc.out_subblock_h,
        out_subblock_w=pc.out_subblock_w,
        out_block_h=pc.out_block_h,
        out_block_w=pc.out_block_w,
        per_core_M=pc.per_core_M,
        per_core_N=pc.per_core_N,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    output_t = qsr.sparse_matmul(
        in0,
        in1,
        sparsity=sparsity,
        nnz=nnz,
        is_input_a_sparse=False,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=dtype,
        output_tile=ttnn.Tile([tile_h, tile_w]),
        program_config=qsr_pc,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest_acc_en,
            packer_l1_acc=packer_l1_acc,
        ),
    )
    output_tensor = ttnn.to_torch(output_t)
    in0_ref = ttnn.to_torch(in0).float()
    in1_ref = ttnn.to_torch(in1).float()
    b, s = in0_ref.shape[0], in0_ref.shape[1]
    for b_i, s_i, e_i in itertools.product(range(b), range(s), range(num_experts)):
        pt_out = torch.matmul(in0_ref[b_i, s_i, :, :], in1_ref[0, e_i, :, :])
        assert_numeric_metrics(
            pt_out,
            output_tensor[b_i, s_i, 0, e_i, :, :],
            atol=0.008 * k,
            rtol=6.313 * k,
            frobenius_threshold=0.001 * k,
            pcc_threshold=0.999,
            check_ulp=False,
        )


# transpose_b: in1 stored [1, S, N, K] (face rows along K) and read as its transpose, as an MoE
# expert-slot tensor whose tiles hold W [N, K]. Shapes of one gate-sized and one down-sized
# projection: S = 8 slots of which 6 are active, out of order.
_TB_SLOTS = 8
_TB_ACTIVE = [6, 1, 4, 0, 7, 3]
_TB_M = 32
_TB_CASES = {
    # case: (W [N, K] per slot, is_input_a_sparse, per_core_N)
    "a_dense": ((2304, 5120), False, 1),
    "a_sparse": ((5120, 2304), True, 2),
}


def _tb_program_config(device, m, n, per_core_n, in0_block_w):
    cores = n // 32 // per_core_n
    cy = next(d for d in range(min(10, cores), 0, -1) if cores % d == 0 and cores // d <= 11)
    grid = device.compute_with_storage_grid_size()
    if cores // cy > grid.x or cy > grid.y:
        pytest.skip(f"needs a {cores // cy}x{cy} core grid, the device has {grid.x}x{grid.y}")
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cores // cy, cy),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=per_core_n,
        per_core_M=max(1, m // 32),
        per_core_N=per_core_n,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )


def _tb_fp4_valued(shape, generator):
    """FP4 E2M1 values times a power of two per 16 consecutive K: every face row has its own
    exponent, so a transposed read that mixed up face rows shows, and with FP8-grid activations
    LoFi forms every product exactly (srcA keeps 5 significant bits), for bfp8_b and bfp4_b alike."""
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    values = grid[torch.randint(0, 8, shape, generator=generator)]
    values *= torch.randint(0, 2, shape, generator=generator) * 2.0 - 1.0
    exponents = torch.randint(-12, -4, (*shape[:-1], shape[-1] // 16), generator=generator).float()
    return (values * torch.exp2(exponents).repeat_interleave(16, dim=-1)).to(torch.bfloat16)


@pytest.fixture(scope="module")
def tb_weights():
    """Host tensors of W [1, S, N, K], built once per module: tilizing these sizes is slow."""
    cache = {}

    def get(n, k, dtype, transpose):
        key = (n, k, dtype, transpose)
        if key not in cache:
            generator = torch.Generator().manual_seed(n)
            if dtype == ttnn.bfloat16:
                w = (torch.randn((1, _TB_SLOTS, n, k), generator=generator) * 0.02).to(torch.bfloat16)
            else:
                w = _tb_fp4_valued((1, _TB_SLOTS, n, k), generator)
            if not transpose:
                w = w.transpose(-1, -2).contiguous()
            cache[key] = ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT)
        return cache[key]

    return get


def _tb_scan_call(device, x, w, case, transpose_b):
    (n, k), a_sparse, per_core_n = _TB_CASES[case]
    mask = torch.zeros((1, 1, 1, _TB_SLOTS))
    mask[0, 0, 0, _TB_ACTIVE] = 1.0
    out = ttnn.sparse_matmul(
        ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.to_device(w, device),
        sparsity=ttnn.from_torch(
            mask.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        ),
        is_input_a_sparse=a_sparse,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        # fp32 out: a bf16 output's own rounding (~1.6e-3 relative L2) would hide the 1e-3 bound below.
        dtype=ttnn.float32,
        program_config=_tb_program_config(device, _TB_M, n, per_core_n, in0_block_w=8),
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True
        ),
        transpose_b=transpose_b,
    )
    return ttnn.to_torch(out).reshape(_TB_SLOTS, _TB_M, n)


@pytest.mark.parametrize("case", list(_TB_CASES))
def test_sparse_matmul_transpose_b_bitwise(device, tb_weights, case):
    """bf16 in1: reading W [N, K] transposed gives the bits of reading the host-transposed [K, N]."""
    (n, k), a_sparse, _ = _TB_CASES[case]
    torch.manual_seed(0)
    x = torch.randn((1, _TB_SLOTS if a_sparse else 1, _TB_M, k)).to(torch.bfloat16)
    got = _tb_scan_call(device, x, tb_weights(n, k, ttnn.bfloat16, True), case, transpose_b=True)
    want = _tb_scan_call(device, x, tb_weights(n, k, ttnn.bfloat16, False), case, transpose_b=False)
    assert got[_TB_ACTIVE].abs().sum() > 0
    assert torch.equal(got, want)


@pytest.mark.parametrize("case", list(_TB_CASES))
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b])
def test_sparse_matmul_transpose_b_block_float(device, tb_weights, case, in1_dtype):
    """bfp in1 packed as W [N, K]: each active slot matches torch on the weights as stored, and the
    inactive slots' places stay zero."""
    (n, k), a_sparse, _ = _TB_CASES[case]
    torch.manual_seed(0)
    x = torch.randn((1, _TB_SLOTS if a_sparse else 1, _TB_M, k)).to(torch.float8_e4m3fn).to(torch.bfloat16)
    w = tb_weights(n, k, in1_dtype, True)
    got = _tb_scan_call(device, x, w, case, transpose_b=True).float()
    w_stored = ttnn.to_torch(w).float()
    for slot in range(_TB_SLOTS):
        if slot not in _TB_ACTIVE:
            assert not got[slot].any(), f"inactive slot {slot} was written"
            continue
        want = x[0, slot if a_sparse else 0].float() @ w_stored[0, slot].T
        rel_l2 = ((got[slot] - want).norm() / want.norm()).item()
        assert rel_l2 <= 1e-3, f"slot {slot}: relative L2 error {rel_l2}"


@pytest.mark.parametrize("n,per_core_n", [(256, 2), (96, 2)], ids=["square", "ragged_n"])
def test_sparse_matmul_transpose_b_small(device, n, per_core_n):
    """Both flags on the same tensors, each against torch. With square W the shapes cannot tell the two
    programs apart, so this also shows that transpose_b is part of the program hash; ragged_n has a
    last core with fewer N tiles than per_core_N."""
    torch.manual_seed(0)
    slots, m, k = 4, 32, 256
    x = torch.randn((1, 1, m, k)).to(torch.bfloat16)
    w = torch.randn((1, slots, n, k)).to(torch.bfloat16)
    mask = torch.tensor([1.0, 0.0, 1.0, 1.0]).reshape(1, 1, 1, slots)
    x_t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    w_t = ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    mask_t = ttnn.from_torch(mask.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    for transpose_b in [False, True] if n == k else [True]:
        pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(math.ceil(n / 32 / per_core_n), 1),
            in0_block_w=2,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=per_core_n,
            per_core_M=1,
            per_core_N=per_core_n,
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        )
        out = ttnn.sparse_matmul(
            x_t,
            w_t,
            sparsity=mask_t,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=pc,
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
            ),
            transpose_b=transpose_b,
        )
        assert tuple(out.shape) == (1, 1, 1, slots, m, n)
        got = ttnn.to_torch(out).reshape(slots, m, n).float()
        for slot in range(slots):
            b = w[0, slot].float()
            want = (x[0, 0].float() @ (b.T if transpose_b else b)) * mask[0, 0, 0, slot]
            torch.testing.assert_close(got[slot], want, atol=0.25, rtol=0.02)


def test_sparse_matmul_transpose_b_rejects_k_mismatch(device, expect_error):
    """Under transpose_b, K is B's last dim: W [.., 256, 128] fits A's K = 256 only untransposed."""
    in0, _, sparsity, nnz, pc, _ = _make_sparse_inputs(device, k=256, n=512)
    in1 = ttnn.from_torch(
        torch.randn((1, 8, 256, 128), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    with expect_error(RuntimeError, "Dimension K"):
        ttnn.sparse_matmul(
            in0,
            in1,
            sparsity=sparsity,
            nnz=nnz,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=pc,
            transpose_b=True,
        )
