
import math

import torch
from torch import nn


class MHA(nn.Module):
    def __init__(self, dimension_model, heads):
        super().__init__()
        if dimension_model <= 0 or heads <= 0 or dimension_model % heads:
            raise ValueError("dimension_model must be positive and divisible by heads")
        self.d = dimension_model
        self.h = heads
        self.dh = dimension_model // heads

        self.WQ = nn.Parameter(torch.empty(self.h, self.d, self.dh))
        self.WK = nn.Parameter(torch.empty(self.h, self.d, self.dh))
        self.WV = nn.Parameter(torch.empty(self.h, self.d, self.dh))
        for weight in (self.WQ, self.WK, self.WV):
            nn.init.xavier_uniform_(weight)
        self.WO = nn.Linear(self.d, self.d)

    def forward(self, input, padding_mask=None):

        if input.ndim != 3 or input.size(-1) != self.d or input.size(1) == 0:
            raise ValueError("input must have shape (batch, nonempty time, dimension_model)")
        batch_size, sequence_length, _ = input.shape
        if padding_mask is not None:
            if padding_mask.shape != input.shape[:2] or padding_mask.dtype != torch.bool:
                raise ValueError("padding_mask must be boolean with shape (batch, time)")
            if padding_mask.device != input.device:
                raise ValueError("padding_mask and input must be on the same device")

        expanded = input.unsqueeze(1)
        Q = torch.matmul(expanded, self.WQ.unsqueeze(0))
        K = torch.matmul(expanded, self.WK.unsqueeze(0))
        V = torch.matmul(expanded, self.WV.unsqueeze(0))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.dh)
        causal_mask = torch.ones(
            sequence_length, sequence_length, device=input.device, dtype=torch.bool
        ).triu(diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
            scores = scores.masked_fill(padding_mask[:, None, :, None], 0.0)

        weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(weights, V).transpose(1, 2).contiguous()
        output = self.WO(output.reshape(batch_size, sequence_length, self.d))
        if padding_mask is not None:
            output = output.masked_fill(padding_mask[:, :, None], 0.0)
        return output
