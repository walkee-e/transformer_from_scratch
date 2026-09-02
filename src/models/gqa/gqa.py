import math

import torch
from torch import nn


class GQA(nn.Module):
    GROUP_SIZE = 2

    def __init__(self, batch_size, context_size, dimesions_model, heads, mask_bool: bool):
        super().__init__()
        self.b = batch_size
        self.c = context_size
        self.d = dimesions_model
        self.h = heads
        self.mask_bool = mask_bool

        self.g = heads // self.GROUP_SIZE
        self.dh = dimesions_model // heads

        self.WQ = nn.Parameter(torch.empty(self.h, self.d, self.dh))
        self.WK = nn.Parameter(torch.empty(self.g, self.d, self.dh))
        self.WV = nn.Parameter(torch.empty(self.g, self.d, self.dh))

        nn.init.xavier_uniform_(self.WQ)
        nn.init.xavier_uniform_(self.WK)
        nn.init.xavier_uniform_(self.WV)

        self.WO = nn.Linear(self.h * self.dh, self.d)

    def forward(self, input):
        batch_size, sequence_length, _ = input.shape
        Q = torch.matmul(input.unsqueeze(1), self.WQ.unsqueeze(0))
        K = torch.matmul(input.unsqueeze(1), self.WK.unsqueeze(0))
        V = torch.matmul(input.unsqueeze(1), self.WV.unsqueeze(0))

        mask = None
        if self.mask_bool:
            mask = torch.triu(
                torch.full(
                    (sequence_length, sequence_length),
                    float("-inf"),
                    device=Q.device,
                    dtype=Q.dtype,
                ),
                diagonal=1,
            )

        attention_outputs = []
        for head in range(self.h):
            kv_head = head % self.g
            q_head = Q[:, head : head + 1]
            k_head = K[:, kv_head : kv_head + 1]
            v_head = V[:, kv_head : kv_head + 1]

            scores = torch.matmul(q_head, k_head.transpose(-2, -1))
            scores = scores / math.sqrt(self.dh)

            if mask is not None:
                scores = scores + mask

            attention = torch.softmax(scores, dim=-1)
            attention_outputs.append(torch.matmul(attention, v_head))

        output = torch.cat(attention_outputs, dim=1)
        output = output.transpose(1, 2).contiguous().reshape(
            batch_size, sequence_length, self.h * self.dh
        )
        return self.WO(output)


class GQA_CrossAttention(GQA):
    def forward(self, input, encoder_input):
        batch_size, query_length, _ = input.shape
        _, key_length, _ = encoder_input.shape

        Q = torch.matmul(input.unsqueeze(1), self.WQ.unsqueeze(0))
        K = torch.matmul(encoder_input.unsqueeze(1), self.WK.unsqueeze(0))
        V = torch.matmul(encoder_input.unsqueeze(1), self.WV.unsqueeze(0))

        mask = None
        if self.mask_bool:
            mask = torch.triu(
                torch.full(
                    (query_length, key_length),
                    float("-inf"),
                    device=Q.device,
                    dtype=Q.dtype,
                ),
                diagonal=1,
            )

        attention_outputs = []
        for head in range(self.h):
            kv_head = head % self.g
            q_head = Q[:, head : head + 1]
            k_head = K[:, kv_head : kv_head + 1]
            v_head = V[:, kv_head : kv_head + 1]

            scores = torch.matmul(q_head, k_head.transpose(-2, -1))
            scores = scores / math.sqrt(self.dh)

            if mask is not None:
                scores = scores + mask

            attention = torch.softmax(scores, dim=-1)
            attention_outputs.append(torch.matmul(attention, v_head))

        output = torch.cat(attention_outputs, dim=1)
        output = output.transpose(1, 2).contiguous().reshape(
            batch_size, query_length, self.h * self.dh
        )
        return self.WO(output)
