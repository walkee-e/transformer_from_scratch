import torch
from torch import nn

BASE = 10000.0

def cos_sin(context_size, head_dim):

    inv_freq = 1.0 / (
        BASE ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32)
            / head_dim
        )
    )
    positions = torch.arange(context_size, dtype=torch.float32)

    angles = torch.outer(positions, inv_freq)

    cos_table = torch.cos(angles)
    sin_table = torch.sin(angles)

    return cos_table, sin_table

def Rope(input):

    _, _, context_size, dimension_head = input.shape

    cos_table, sin_table = cos_sin(context_size, dimension_head)

    C = input.size(2)

    input_even = input[..., 0::2] 
    input_odd = input[..., 1::2]  

    cos = cos_table[:C].to(
        device=input.device,
        dtype=input.dtype,
    )
    sin = sin_table[:C].to(
        device=input.device,
        dtype=input.dtype,
    )

    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    input_even_rotated = input_even * cos - input_odd * sin
    input_odd_rotated = input_even * sin + input_odd * cos

    input_rotated = torch.stack(
        (input_even_rotated, input_odd_rotated),
        dim=-1,
    ).flatten(-2)

    return input_rotated

