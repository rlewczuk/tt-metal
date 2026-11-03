# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
import math
import ttnn

TILE_HEIGHT = 32
TILE_WIDTH = 32


compute_kernel_options = [False, True]
compute_kernel_ids = ["fp32_dest_acc_en=False", "fp32_dest_acc_en=True"]


def round_up(a, b):
    """
    Round up a to the nearest multiple of b
    """
    return b * math.ceil(a / b)


def get_compute_kernel_options(fp32_dest_acc_en):
    if fp32_dest_acc_en is None:
        return None
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        packer_l1_acc=False,
    )


def to_torch(ttnn_tensor, *, shape=None):
    """
    Converts a ttnn tensor to a torch tensor. If ttnn tensor is None, returns None.
    If shape specified, reshapes the resulting torch tensor to the given shape.
    """
    if ttnn_tensor is None:
        return None
    torch_tensor = ttnn.to_torch(ttnn_tensor)
    if shape is not None:
        torch_tensor = torch_tensor.reshape(shape)
    return torch_tensor


def to_ttnn(
    torch_tensor,
    *,
    device=None,
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    memory_config=None,
    shape=None,
):
    """
    Converts a torch tensor to a ttnn tensor, with optional arguments to control
    the device, data type, memory layout, and memory configuration. The tensor can
    also be reshaped if a shape is provided. If the torch tensor is a scalar (a tensor
    with zero dimensions), it will be automatically reshaped to have a shape of [1, 1].
    """
    if torch_tensor is None:
        return None
    if shape is not None:
        torch_tensor = torch_tensor.reshape(shape)
    if len(torch_tensor.shape) == 0:
        torch_tensor = torch_tensor.reshape([1, 1])
    return ttnn.from_torch(
        torch_tensor,
        device=device,
        dtype=dtype,
        layout=layout,
        memory_config=memory_config,
    )


# For keepdim in torch
def filter_indices(output_shape, dims):
    def not_in_dims(index_value_pair):
        index, value = index_value_pair
        return index not in dims

    filtered_elements = list(filter(not_in_dims, enumerate(output_shape)))
    filtered_values = [value for index, value in filtered_elements]

    return filtered_values


# For keepdim in tt
def filter_indices_with_last_two(output_shape, dims):
    last_two_elements = output_shape[-2:]
    remaining_elements = output_shape[:-2]

    def not_in_dims(index_value_pair):
        index, _ = index_value_pair
        return index not in dims

    filtered_remaining_elements = list(filter(not_in_dims, enumerate(remaining_elements)))
    filtered_remaining_values = [value for index, value in filtered_remaining_elements]
    final_output_shape = filtered_remaining_values + last_two_elements

    return final_output_shape


def compute_output_shape(input_shape, dim, keepdim=False):
    if dim is None or dim == []:
        dim = list(range(len(input_shape)))

    if isinstance(dim, int):
        dim = [dim]

    output_shape = list(input_shape)

    for d in dim:
        output_shape[d] = 1

    if keepdim:
        torch_output_shape = output_shape.copy()
        tt_output_shape = output_shape.copy()
    else:
        torch_output_shape = filter_indices(output_shape, dim)
        tt_output_shape = filter_indices_with_last_two(output_shape, dim)

    return torch_output_shape, tt_output_shape


def check_dim(input_shape, dim, keepdim):
    if type(dim) == int and dim >= len(input_shape):
        pytest.skip("dim bigger than input rank")

    if type(dim) == list:
        for i in dim:
            if i >= len(input_shape):
                pytest.skip("dim bigger than input rank")

    if keepdim == False:
        if dim in [None, []]:
            pytest.skip("`keepdim == false` don't support last 2-dim")

        if type(dim) == int and len(input_shape) - 2 <= dim:
            pytest.skip("`keepdim == false` don't support last 2-dim")

        if type(dim) == list:
            for i in dim:
                if len(input_shape) - 2 <= i:
                    pytest.skip("`keepdim == false` don't support last 2-dim")


def get_lib_dtype(lib, dtype):
    """
    Maps string-based data types to their corresponding library-specific dtypes.

    Parameters:
    lib: library module (e.g., torch, ttnn)
        The library for which the dtype mapping is required.
    dtype: str
        The string representation of the data type (e.g., 'bfloat16', 'float32', 'int32', 'bfloat8_b').

    Returns:
    Corresponding library-specific dtype or None if not found.
    """
    if hasattr(lib, "bfloat8_b") and dtype == "bfloat8_b":
        return lib.bfloat8_b
    else:
        dtype_map = {
            "bfloat16": lib.bfloat16,
            "float32": lib.float32,
            "int32": lib.int32,
        }
        return dtype_map.get(dtype, None)


def get_ttnn_torch_dtype(ttnn_dtype: ttnn.DataType) -> torch.dtype:
    """
    Maps a ttnn.DataType to the corresponding torch dtype that can handle them.
    Parameters:
    ttnn_dtype: ttnn.DataType
        The ttnn data type to be mapped.
    Returns:
    torch.dtype or None
        The corresponding torch dtype if the mapping exists, otherwise None.
    """
    dtype_map = {
        ttnn.bfloat16: torch.bfloat16,
        ttnn.float32: torch.float32,
        ttnn.bfloat8_b: torch.bfloat16,
        ttnn.int32: torch.int32,
    }
    return dtype_map.get(ttnn_dtype, None)


def create_ttnn_tilized_tensor(torch_tensor, device, dtype, pad_value=float("nan")):
    return ttnn.from_torch(torch_tensor, device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, pad_value=pad_value)


def bf16_exact_patterns():
    """Every bf16 bit pattern with biased exponent 1-19, both signs, and +-0, padded with 1.0 to whole tiles.

    Returns the values as a [-1, 32] bf16 tensor and the number of real patterns. The small normals show an
    error as small as 2^-127; denormals are left out (the hardware flushes them).
    """
    patterns = [0x0000, 0x8000] + [s | (e << 7) | m for e in range(1, 20) for m in range(128) for s in (0, 0x8000)]
    n = -(-len(patterns) // 1024) * 1024
    bits = torch.tensor(patterns + [0x3F80] * (n - len(patterns)), dtype=torch.int32).to(torch.int16)
    return bits.view(torch.bfloat16).reshape(-1, 32), len(patterns)


def assert_bitwise_equal_except_neg_zero(expected, actual):
    """Compare as fp32 bits; -0 is expected as +0 (the packer and the fp32-Dst ELWADD copy turn -0 into +0)."""
    want = expected.float().flatten()
    want = torch.where(want == 0, torch.zeros_like(want), want).view(torch.int32)
    got = actual.float().flatten().view(torch.int32)
    bad = (want != got).nonzero().flatten()
    assert bad.numel() == 0, f"{bad.numel()} values changed, first: " + ", ".join(
        f"{int(want[i]) & 0xFFFFFFFF:08x}->{int(got[i]) & 0xFFFFFFFF:08x}" for i in bad[:8]
    )
