# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Op-level tests for the indexed/gather mode of ttnn.sparse_matmul.

The new optional `indices` operand is exercised with a hard-coded, NON-MONOTONIC id list, proving
(1) it compiles + runs without hanging (kernel lockstep), (2) it matches a torch reference, (3) the
`is_input_a_sparse=True` compact-A path, (4) bf4 weight addressing by arbitrary group id, (5) that a
program-cache hit re-dispatches a *different* indices buffer correctly, (6) that the dense
sparsity-scan path is value-identical when `indices` is absent, and (7) that the operand's host-side
contract is enforced.
"""

import math

from loguru import logger
import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import comp_pcc
from tests.ttnn.utils_for_testing import assert_numeric_metrics


def _sparse_pc(m, n, tile_h, tile_w):
    """A 1D-optimized program config that spreads N across a core grid with per_core_N=1, mirroring
    the production gather caller (an MoE expert projection)."""
    nt = int(math.ceil(n / tile_w))
    cx, cy = 1, 1
    for d in range(min(10, nt), 0, -1):
        if nt % d == 0 and nt // d <= 10:
            cx, cy = nt // d, d
            break
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cx, cy),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=max(tile_h, m) // tile_h,
        per_core_N=1,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )


def _make_indices(active_ids, device):
    """[1,1,1,num_active] UINT16 ROW_MAJOR device tensor of group ids (compact-output slot order)."""
    t = torch.tensor(active_ids, dtype=torch.int32).reshape(1, 1, 1, len(active_ids))
    return ttnn.from_torch(t, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def _make_sparsity(active_ids, num_experts, device):
    """[1,1,1,E] bf16 ROW_MAJOR mask, nonzero exactly at the active group ids.

    In indexed mode neither kernel reads this tensor -- the indexed loop visits only active groups, so
    there is no validity scan -- but `sparsity` remains a required positional operand of the op.
    """
    s = torch.zeros(1, 1, 1, num_experts, dtype=torch.float32)
    for e in active_ids:
        s[0, 0, 0, e] = 1.0
    return ttnn.from_torch(s.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


@pytest.mark.parametrize("num_experts", [16, 256])
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_gather_gate_up(device, num_experts, in1_dtype):
    """gate_up-like: A is dense/broadcast [1,1,1,K], B = expert weights [1,E,K,N], is_input_b_sparse.
    Compact output slot i must equal in0 @ in1[active_ids[i]]."""
    torch.manual_seed(0)
    tile_h, tile_w = 32, 32
    m, k, n = 32, 128, 256
    # A non-monotonic active set (the bf4-addressing-by-arbitrary-index check).
    active_ids = [num_experts - 1, 5, num_experts - 2, 12, 1, num_experts // 2, 7, 0][: min(8, num_experts)]
    num_active = len(active_ids)

    in0 = torch.randn((1, 1, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)

    in0_t = ttnn.from_torch(in0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    in1_t = ttnn.from_torch(in1, dtype=in1_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    sparsity_t = _make_sparsity(active_ids, num_experts, device)
    indices_t = _make_indices(active_ids, device)

    out_t = ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        indices=indices_t,
        is_input_a_sparse=False,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=_sparse_pc(m, n, tile_h, tile_w),
    )
    out = ttnn.to_torch(out_t).reshape(num_active, m, n)
    logger.info(f"gate_up gather out shape {tuple(out_t.shape)} -> compact [{num_active}, {m}, {n}]")

    in1_f = in1.float()
    for i, e in enumerate(active_ids):
        ref = torch.matmul(in0[0, 0].float(), in1_f[0, e])
        assert_numeric_metrics(
            ref, out[i].float(), atol=0.05 * k, rtol=10.0 * k, frobenius_threshold=0.01 * k, pcc_threshold=0.99
        )


@pytest.mark.parametrize("num_experts", [16, 256])
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_gather_down(device, num_experts, in1_dtype):
    """down-like: A is COMPACT [1,num_active,1,I] (one row per active expert), B = [1,E,I,H], both
    sparse. Compact output slot i must equal A[i] @ B[active_ids[i]] (A indexed by i, B by id)."""
    torch.manual_seed(1)
    tile_h, tile_w = 32, 32
    m, k, n = 32, 128, 256  # m=intermediate-row tile, k=I, n=H
    active_ids = [num_experts - 1, 3, num_experts - 2, 9, 2, num_experts // 2, 11, 0][: min(8, num_experts)]
    num_active = len(active_ids)

    a_compact = torch.randn((1, num_active, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)

    a_t = ttnn.from_torch(a_compact, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    in1_t = ttnn.from_torch(in1, dtype=in1_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    sparsity_t = _make_sparsity(active_ids, num_experts, device)
    indices_t = _make_indices(active_ids, device)

    out_t = ttnn.sparse_matmul(
        a_t,
        in1_t,
        sparsity=sparsity_t,
        indices=indices_t,
        is_input_a_sparse=True,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=_sparse_pc(m, n, tile_h, tile_w),
    )
    out = ttnn.to_torch(out_t).reshape(num_active, m, n)
    logger.info(f"down gather out shape {tuple(out_t.shape)} -> compact [{num_active}, {m}, {n}]")

    in1_f = in1.float()
    for i, e in enumerate(active_ids):
        ref = torch.matmul(a_compact[0, i].float(), in1_f[0, e])
        assert_numeric_metrics(
            ref, out[i].float(), atol=0.05 * k, rtol=10.0 * k, frobenius_threshold=0.01 * k, pcc_threshold=0.99
        )


def test_gather_program_cache_reuses_with_new_indices(device):
    """A cached program must re-dispatch a *different* indices buffer.

    The indices address is patched in override_runtime_arguments; if that patch were missing or wrong,
    the second call would silently gather the first call's groups. Run the same configuration twice
    with two equal-shaped, separately allocated, non-monotonic id lists and require (a) no new program
    cache entry and (b) each output to match its own reference."""
    torch.manual_seed(3)
    tile_h, tile_w = 32, 32
    m, k, n = 32, 128, 256
    num_experts = 16
    active_ids_a = [15, 2, 9, 0, 13, 4, 7, 11]
    active_ids_b = [1, 14, 6, 12, 3, 10, 5, 8]
    num_active = len(active_ids_a)
    assert len(active_ids_b) == num_active
    assert active_ids_a != active_ids_b

    in0 = torch.randn((1, 1, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)
    in0_t = ttnn.from_torch(in0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    in1_t = ttnn.from_torch(in1, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    program_config = _sparse_pc(m, n, tile_h, tile_w)

    # Allocate both id lists (and both masks) up front so they land at distinct addresses.
    sparsity_a = _make_sparsity(active_ids_a, num_experts, device)
    indices_a = _make_indices(active_ids_a, device)
    sparsity_b = _make_sparsity(active_ids_b, num_experts, device)
    indices_b = _make_indices(active_ids_b, device)
    assert indices_a.buffer_address() != indices_b.buffer_address()

    def run(sparsity_t, indices_t):
        out_t = ttnn.sparse_matmul(
            in0_t,
            in1_t,
            sparsity=sparsity_t,
            indices=indices_t,
            is_input_a_sparse=False,
            is_input_b_sparse=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=program_config,
        )
        return ttnn.to_torch(out_t).reshape(num_active, m, n)

    out_a = run(sparsity_a, indices_a)
    cache_entries_after_first = device.num_program_cache_entries()
    out_b = run(sparsity_b, indices_b)
    cache_entries_after_second = device.num_program_cache_entries()
    assert (
        cache_entries_after_second == cache_entries_after_first
    ), "the second indexed call should reuse the cached program"

    in1_f = in1.float()
    for out, active_ids, tag in ((out_a, active_ids_a, "first"), (out_b, active_ids_b, "second")):
        for i, e in enumerate(active_ids):
            ref = torch.matmul(in0[0, 0].float(), in1_f[0, e])
            logger.info(f"{tag} call, compact slot {i} -> group {e}")
            assert_numeric_metrics(
                ref, out[i].float(), atol=0.05 * k, rtol=10.0 * k, frobenius_threshold=0.01 * k, pcc_threshold=0.99
            )


def test_indices_absent_is_unchanged(device):
    """With no `indices`, the op must produce the unchanged dense [.., E, M, N] result: the active
    slots hold their products and the skipped slots stay zero-filled. Guards the claim that the
    gather operand is the sole trigger and the legacy path is untouched."""
    torch.manual_seed(2)
    tile_h, tile_w = 32, 32
    m, k, n = 32, 128, 256
    num_experts = 16
    active_ids = [3, 7, 11, 0]

    in0 = torch.randn((1, 1, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)
    in0_t = ttnn.from_torch(in0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    in1_t = ttnn.from_torch(in1, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    sparsity_t = _make_sparsity(active_ids, num_experts, device)

    out_t = ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        nnz=len(active_ids),
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=_sparse_pc(m, n, tile_h, tile_w),
    )
    # Dense expert axis (= E), not compact.
    assert out_t.shape[-3] == num_experts, f"expected dense E={num_experts} axis, got shape {tuple(out_t.shape)}"

    out = ttnn.to_torch(out_t).reshape(num_experts, m, n).float()
    in1_f = in1.float()
    for e in range(num_experts):
        if e in active_ids:
            ref = torch.matmul(in0[0, 0].float(), in1_f[0, e])
            assert_numeric_metrics(
                ref, out[e], atol=0.05 * k, rtol=10.0 * k, frobenius_threshold=0.01 * k, pcc_threshold=0.99
            )
        else:
            assert torch.count_nonzero(out[e]) == 0, f"inactive expert slot {e} must stay zero-filled"


####################################################################################################
# Host-side contract on the `indices` operand
####################################################################################################


def _contract_inputs(device, num_experts=16, m=32, k=128, n=256):
    torch.manual_seed(4)
    in0 = torch.randn((1, 1, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)
    in0_t = ttnn.from_torch(in0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    in1_t = ttnn.from_torch(in1, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    active_ids = [3, 7, 11, 0]
    sparsity_t = _make_sparsity(active_ids, num_experts, device)
    return in0_t, in1_t, sparsity_t, active_ids, _sparse_pc(m, n, 32, 32), (m, k, n, num_experts)


def _run_indexed(in0_t, in1_t, sparsity_t, indices_t, pc, **kwargs):
    return ttnn.sparse_matmul(
        in0_t,
        in1_t,
        sparsity=sparsity_t,
        indices=indices_t,
        is_input_a_sparse=False,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        program_config=pc,
        **kwargs,
    )


def test_indices_rejects_multi_stick_shape(device, expect_error):
    """The id list is fetched with a single page-0 read, so it must live in one ROW_MAJOR stick.
    A same-volume [1,1,N,1] tensor is N separate one-element pages."""
    in0_t, in1_t, sparsity_t, active_ids, pc, _ = _contract_inputs(device)
    t = torch.tensor(active_ids, dtype=torch.int32).reshape(1, 1, len(active_ids), 1)
    indices_t = ttnn.from_torch(t, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    with expect_error(RuntimeError, "single ROW_MAJOR stick"):
        _run_indexed(in0_t, in1_t, sparsity_t, indices_t, pc)


def test_indices_rejects_host_tensor(device, expect_error):
    """A host id list must never reach the program factory, which dispatches its buffer address.

    is_allocated() alone is true for host tensors, so the op validates device storage explicitly; the
    generic device-operation launch guard happens to reject this case one layer earlier, which is why
    the message below is the framework's rather than sparse_matmul's. The op's own check still covers
    what the framework does not: an indices tensor resident on a *different* device than the inputs.
    """
    in0_t, in1_t, sparsity_t, active_ids, pc, _ = _contract_inputs(device)
    t = torch.tensor(active_ids, dtype=torch.int32).reshape(1, 1, 1, len(active_ids))
    indices_t = ttnn.from_torch(t, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)  # no device=

    with expect_error(RuntimeError, "Device Operations expect device tensors as inputs"):
        _run_indexed(in0_t, in1_t, sparsity_t, indices_t, pc)


def test_indices_rejects_wrong_dtype(device, expect_error):
    in0_t, in1_t, sparsity_t, active_ids, pc, _ = _contract_inputs(device)
    t = torch.tensor(active_ids, dtype=torch.int32).reshape(1, 1, 1, len(active_ids))
    indices_t = ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    with expect_error(RuntimeError, "indices must be UINT16 dtype"):
        _run_indexed(in0_t, in1_t, sparsity_t, indices_t, pc)


def test_indices_rejects_more_than_num_groups(device, expect_error):
    """num_active must be <= the number of sparse groups in B, which is B's group axis (not the
    product of A's and B's batch lengths)."""
    in0_t, in1_t, sparsity_t, _, pc, dims = _contract_inputs(device)
    num_experts = dims[3]
    indices_t = _make_indices(list(range(num_experts)) + [0], device)

    with expect_error(RuntimeError, "must be <= the number of sparse groups"):
        _run_indexed(in0_t, in1_t, sparsity_t, indices_t, pc)


def test_indices_rejects_nnz(device, expect_error):
    """nnz would be silently ignored in indexed mode (the loop count is num_active)."""
    in0_t, in1_t, sparsity_t, active_ids, pc, _ = _contract_inputs(device)
    indices_t = _make_indices(active_ids, device)

    with expect_error(RuntimeError, "must not be supplied together with indices"):
        _run_indexed(in0_t, in1_t, sparsity_t, indices_t, pc, nnz=len(active_ids))


def test_indices_requires_input_b_sparse(device, expect_error):
    """The ids address B's sparse-group axis, so B must be the sparse operand."""
    torch.manual_seed(6)
    m, k, n = 32, 128, 256
    # A-sparse-only mode: the sparsity length is A's batch length, which is 1 for [1,1,M,K].
    in0_t = ttnn.from_torch(
        torch.randn((1, 1, m, k), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    in1_t = ttnn.from_torch(
        torch.randn((1, 1, k, n), dtype=torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device
    )
    sparsity_t = ttnn.from_torch(
        torch.ones((1, 1, 1, 1), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    indices_t = _make_indices([0], device)

    with expect_error(RuntimeError, "requires is_input_b_sparse"):
        ttnn.sparse_matmul(
            in0_t,
            in1_t,
            sparsity=sparsity_t,
            indices=indices_t,
            is_input_a_sparse=True,
            is_input_b_sparse=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=_sparse_pc(m, n, 32, 32),
        )


def test_indices_rejects_mismatched_optional_output(device, expect_error):
    """A preallocated output must have the indexed (compact) shape: a full-E tensor would be left with
    holes, and an undersized one would be written out of bounds."""
    in0_t, in1_t, sparsity_t, active_ids, pc, dims = _contract_inputs(device)
    m, _, n, num_experts = dims
    indices_t = _make_indices(active_ids, device)
    full_e_output = ttnn.from_torch(
        torch.zeros((1, 1, 1, num_experts, m, n), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    with expect_error(RuntimeError, "must match the indexed output shape"):
        _run_indexed(in0_t, in1_t, sparsity_t, indices_t, pc, optional_output_tensor=full_e_output)


def test_indexed_optional_output(device):
    """The indexed-shaped preallocated output is accepted and receives the gathered results."""
    torch.manual_seed(5)
    tile_h, tile_w = 32, 32
    m, k, n = 32, 128, 256
    num_experts = 16
    active_ids = [13, 1, 8, 4]
    num_active = len(active_ids)

    in0 = torch.randn((1, 1, m, k), dtype=torch.bfloat16)
    in1 = torch.randn((1, num_experts, k, n), dtype=torch.bfloat16)
    in0_t = ttnn.from_torch(in0, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    in1_t = ttnn.from_torch(in1, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    sparsity_t = _make_sparsity(active_ids, num_experts, device)
    indices_t = _make_indices(active_ids, device)
    preallocated = ttnn.from_torch(
        torch.full((1, 1, 1, num_active, m, n), 99.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )

    out_t = _run_indexed(
        in0_t, in1_t, sparsity_t, indices_t, _sparse_pc(m, n, tile_h, tile_w), optional_output_tensor=preallocated
    )
    out = ttnn.to_torch(out_t).reshape(num_active, m, n).float()

    in1_f = in1.float()
    for i, e in enumerate(active_ids):
        ref = torch.matmul(in0[0, 0].float(), in1_f[0, e])
        assert_numeric_metrics(
            ref, out[i], atol=0.05 * k, rtol=10.0 * k, frobenius_threshold=0.01 * k, pcc_threshold=0.99
        )


@pytest.mark.parametrize("compact_a", [False, True], ids=["broadcast_a", "compact_a"])
@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
@pytest.mark.parametrize("n,grid,per_core_n,out_block_w", [(32, (1, 1), 1, 1), (96, (2, 1), 2, 2), (128, (1, 1), 4, 2)])
@pytest.mark.parametrize("fp32_dest_acc_en,packer_l1_acc", [(True, False), (False, False), (True, True)])
def test_indexed_bias_and_cache_rebinding(
    device, compact_a, weight_dtype, n, grid, per_core_n, out_block_w, fp32_dest_acc_en, packer_l1_acc
):
    """Each compact group uses its own bias, including on cache hits with new indices and bias buffers."""
    torch.manual_seed(81)
    experts, active, m, k = 8, 3, 64, 128
    a = torch.randn(1, active if compact_a else 1, m, k, dtype=torch.bfloat16)
    b = torch.randn(1, experts, k, n, dtype=torch.bfloat16)
    a_tt = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b_tt = ttnn.from_torch(b, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    # Use the quantized operand as the independent matmul reference, so BF4 quantization cannot hide bias errors.
    b_quantized = ttnn.to_torch(b_tt).float()
    config = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(*grid),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=out_block_w,
        per_core_M=m // 32,
        per_core_N=per_core_n,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=packer_l1_acc,
    )
    cases = []
    for ids, sign in [([7, 1, 5], 1), ([4, 6, 0], -1)]:
        bias = (torch.randn(experts, 1, n) * 4 + sign * 8).to(torch.bfloat16)
        bias_tt = ttnn.from_torch(bias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        cases.append((ids, bias, bias_tt, _make_indices(ids, device), _make_sparsity(ids, experts, device)))
    assert cases[0][2].buffer_address() != cases[1][2].buffer_address()

    for call, (ids, bias, bias_tt, indices, sparsity) in enumerate(cases):
        result = ttnn.sparse_matmul(
            a_tt,
            b_tt,
            sparsity=sparsity,
            indices=indices,
            bias=bias_tt,
            is_input_a_sparse=compact_a,
            is_input_b_sparse=True,
            program_config=config,
            compute_kernel_config=kernel_config,
        )
        actual = ttnn.to_torch(result).reshape(active, m, n).float()
        if call == 0:
            cache_entries = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == cache_entries
        if not fp32_dest_acc_en:
            unbiased_tt = ttnn.sparse_matmul(
                a_tt,
                b_tt,
                sparsity=sparsity,
                indices=indices,
                is_input_a_sparse=compact_a,
                is_input_b_sparse=True,
                program_config=config,
                compute_kernel_config=kernel_config,
            )
            unbiased = ttnn.to_torch(unbiased_tt).reshape(active, m, n).float()
            unbiased_tt.deallocate(True)
            cache_entries = device.num_program_cache_entries()
        for slot, expert in enumerate(ids):
            matmul_reference = a[0, slot if compact_a else 0].float() @ b_quantized[0, expert]
            expected = matmul_reference + bias[expert].float()
            if not fp32_dest_acc_en:
                # BF16 K-block accumulation already exceeds 0.3 absolute error
                # without bias on these unscaled inputs. Check the full result
                # independently, then isolate bias from that accumulation error.
                assert comp_pcc(expected, actual[slot], pcc=0.999)[0]
                rounding_bound = torch.finfo(torch.bfloat16).eps * (unbiased[slot].abs() + bias[expert].float().abs())
                bias_error = (actual[slot] - unbiased[slot] - bias[expert].float()).abs()
                assert (bias_error <= rounding_bound).all(), "Fused bias exceeds BF16 operand rounding bound"
            else:
                torch.testing.assert_close(actual[slot], expected, atol=0.3, rtol=0.03)


@pytest.mark.parametrize("invalid", ["no_indices", "dtype", "layout", "groups", "width"])
def test_indexed_bias_contract(device, expect_error, invalid):
    a, b, sparsity, ids, config, (_, _, n, experts) = _contract_inputs(device)
    indices = None if invalid == "no_indices" else _make_indices(ids, device)
    shape = (experts - 1 if invalid == "groups" else experts, 1, n + 32 if invalid == "width" else n)
    bias = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat8_b if invalid == "dtype" else ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT if invalid == "layout" else ttnn.TILE_LAYOUT,
        device=device,
    )
    messages = {
        "no_indices": "bias requires indices",
        "dtype": "bias must be BFLOAT16",
        "layout": "bias must be TILE",
        "groups": "bias must have padded shape",
        "width": "bias must have padded shape",
    }
    with expect_error(RuntimeError, messages[invalid]):
        _run_indexed(a, b, sparsity, indices, config, bias=bias)


# transpose_b: in1 stored [1, S, N, K] (face rows along K) and read as its transpose, as an MoE
# expert-slot tensor whose tiles hold W [N, K]. A gate-sized projection over S = 8 slots, 6 of them
# listed out of order; A dense (one row block for every slot) or grouped (one row block per listed slot).
_TB_SLOTS = 8
_TB_ACTIVE = [6, 1, 4, 0, 7, 3]
_TB_N, _TB_K = 2304, 5120
_TB_CASES = {"a_dense": (False, 32), "a_grouped": (True, 64)}  # case: (is_input_a_sparse, M)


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

    def get(dtype, transpose):
        if (dtype, transpose) not in cache:
            generator = torch.Generator().manual_seed(0)
            shape = (1, _TB_SLOTS, _TB_N, _TB_K)
            if dtype == ttnn.bfloat16:
                w = (torch.randn(shape, generator=generator) * 0.02).to(torch.bfloat16)
            else:
                w = _tb_fp4_valued(shape, generator)
            if not transpose:
                w = w.transpose(-1, -2).contiguous()
            cache[(dtype, transpose)] = ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT)
        return cache[(dtype, transpose)]

    return get


def _tb_indexed_call(device, x, w, case, transpose_b):
    a_sparse, m = _TB_CASES[case]
    cores = _TB_N // 32
    cy = next(d for d in range(min(10, cores), 0, -1) if cores % d == 0 and cores // d <= 11)
    grid = device.compute_with_storage_grid_size()
    if cores // cy > grid.x or cy > grid.y:
        pytest.skip(f"needs a {cores // cy}x{cy} core grid, the device has {grid.x}x{grid.y}")
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(cores // cy, cy),
        in0_block_w=8,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=m // 32,
        per_core_N=1,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    out = ttnn.sparse_matmul(
        ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        ttnn.to_device(w, device),
        sparsity=_make_sparsity(_TB_ACTIVE, _TB_SLOTS, device),
        indices=_make_indices(_TB_ACTIVE, device),
        is_input_a_sparse=a_sparse,
        is_input_b_sparse=True,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        # fp32 out: a bf16 output's own rounding (~1.6e-3 relative L2) would hide the 1e-3 bound below.
        dtype=ttnn.float32,
        program_config=pc,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True
        ),
        transpose_b=transpose_b,
    )
    return ttnn.to_torch(out).reshape(len(_TB_ACTIVE), m, _TB_N)


def _tb_x(case, fp8_grid):
    a_sparse, m = _TB_CASES[case]
    torch.manual_seed(0)
    x = torch.randn((1, len(_TB_ACTIVE) if a_sparse else 1, m, _TB_K))
    return (x.to(torch.float8_e4m3fn) if fp8_grid else x).to(torch.bfloat16)


@pytest.mark.parametrize("case", list(_TB_CASES))
def test_indexed_transpose_b_bitwise(device, tb_weights, case):
    """bf16 in1: reading W [N, K] transposed gives the bits of reading the host-transposed [K, N]."""
    x = _tb_x(case, fp8_grid=False)
    got = _tb_indexed_call(device, x, tb_weights(ttnn.bfloat16, True), case, transpose_b=True)
    want = _tb_indexed_call(device, x, tb_weights(ttnn.bfloat16, False), case, transpose_b=False)
    assert got.abs().sum() > 0
    assert torch.equal(got, want)


@pytest.mark.parametrize("case", list(_TB_CASES))
@pytest.mark.parametrize("in1_dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b])
def test_indexed_transpose_b_block_float(device, tb_weights, case, in1_dtype):
    """bfp in1 packed as W [N, K]: compact slot i matches torch on the stored weights of slot indices[i]."""
    a_sparse, _ = _TB_CASES[case]
    x = _tb_x(case, fp8_grid=True)
    w = tb_weights(in1_dtype, True)
    got = _tb_indexed_call(device, x, w, case, transpose_b=True).float()
    w_stored = ttnn.to_torch(w).float()
    for i, slot in enumerate(_TB_ACTIVE):
        want = x[0, i if a_sparse else 0].float() @ w_stored[0, slot].T
        rel_l2 = ((got[i] - want).norm() / want.norm()).item()
        assert rel_l2 <= 1e-3, f"slot {slot}: relative L2 error {rel_l2}"


@pytest.mark.parametrize("compact_a", [False, True], ids=["broadcast_a", "compact_a"])
def test_indexed_transpose_b_bias(device, compact_a):
    """The fused bias stays along N when in1 is read transposed."""
    torch.manual_seed(81)
    experts, ids, m, k, n = 8, [7, 1, 5], 64, 128, 96
    a = torch.randn(1, len(ids) if compact_a else 1, m, k, dtype=torch.bfloat16)
    b = torch.randn(1, experts, n, k, dtype=torch.bfloat16)
    bias = (torch.randn(experts, 1, n) * 4 + 8).to(torch.bfloat16)
    b_tt = ttnn.from_torch(b, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    b_stored = ttnn.to_torch(b_tt).float()
    result = ttnn.sparse_matmul(
        ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        b_tt,
        sparsity=_make_sparsity(ids, experts, device),
        indices=_make_indices(ids, device),
        bias=ttnn.from_torch(bias, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
        is_input_a_sparse=compact_a,
        is_input_b_sparse=True,
        program_config=ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=ttnn.CoreCoord(2, 1),
            in0_block_w=1,
            out_subblock_h=1,
            out_subblock_w=1,
            out_block_h=1,
            out_block_w=2,
            per_core_M=m // 32,
            per_core_N=2,
            fuse_batch=False,
            fused_activation=None,
            mcast_in0=True,
        ),
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True
        ),
        transpose_b=True,
    )
    actual = ttnn.to_torch(result).reshape(len(ids), m, n).float()
    for slot, expert in enumerate(ids):
        expected = a[0, slot if compact_a else 0].float() @ b_stored[0, expert].T + bias[expert].float()
        torch.testing.assert_close(actual[slot], expected, atol=0.3, rtol=0.03)
