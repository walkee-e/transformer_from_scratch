import torch
import math
from torch import nn

from models.rope.rope import Rope

class MHA(nn.Module):
    def __init__(self,batch_size, context_size, dimesions_model, heads, mask_bool : bool, use_rope=False):
        super().__init__()
        self.b = batch_size
        self.c = context_size
        self.d = dimesions_model
        self.h = heads
        self.mask_bool = mask_bool
        self.use_rope = use_rope

        self.dh = (dimesions_model // heads)

        self.WQ = nn.Parameter(torch.empty(self.h, self.d, self.dh))
        self.WK = nn.Parameter(torch.empty(self.h, self.d, self.dh))
        self.WV = nn.Parameter(torch.empty(self.h, self.d, self.dh))

        nn.init.xavier_uniform_(self.WQ)
        nn.init.xavier_uniform_(self.WK)
        nn.init.xavier_uniform_(self.WV)

        self.WO = nn.Linear(self.h * self.dh, self.d)

    def forward(self, input, key_padding_mask=None, query_padding_mask=None):
        batch_size, sequence_length, _ = input.shape
        input = input.unsqueeze(1)
        WQ = self.WQ.unsqueeze(0)
        WK = self.WK.unsqueeze(0)
        WV = self.WV.unsqueeze(0)

        Q = torch.matmul(input, WQ)
        K = torch.matmul(input, WK)
        V = torch.matmul(input, WV)

        if self.use_rope:
            Q = Rope(Q)
            K = Rope(K)

        KT = K.transpose(-2, -1)

        QK_t = torch.matmul(Q, KT)
        QK_t = QK_t / math.sqrt(self.dh)

        if self.mask_bool == True:
            mask = torch.triu(
                torch.full(
                    (sequence_length, sequence_length),
                    float("-inf"),
                    device=QK_t.device,
                    dtype=QK_t.dtype,
                ),
                diagonal=1,
            )
            QK_t = QK_t + mask

        if key_padding_mask is not None:
            QK_t = QK_t.masked_fill(
                key_padding_mask[:, None, None, :],
                float("-inf"),
            )

        softmax_QK_t = torch.softmax(QK_t, dim=-1)
        softmax_QK_t_V = torch.matmul(softmax_QK_t, V)

        softmax_QK_t_V = softmax_QK_t_V.transpose(1, 2).contiguous()
        softmax_QK_t_V = softmax_QK_t_V.reshape(
            batch_size,
            sequence_length,
            self.h * self.dh,
        )
        logits = self.WO(softmax_QK_t_V)

        if query_padding_mask is not None:
            logits = logits.masked_fill(
                query_padding_mask[:, :, None],
                0.0,
            )

        return logits

class MHA_CrossAttention(MHA):
    def forward(
        self,
        input,
        encoder_input,
        key_padding_mask=None,
        query_padding_mask=None,
    ):
        batch_size, query_length, _ = input.shape
        _, key_length, _ = encoder_input.shape

        input = input.unsqueeze(1)
        encoder_input = encoder_input.unsqueeze(1)
        
        WQ = self.WQ.unsqueeze(0)
        WK = self.WK.unsqueeze(0)
        WV = self.WV.unsqueeze(0)

        Q = torch.matmul(input, WQ)
        K = torch.matmul(encoder_input, WK)
        V = torch.matmul(encoder_input, WV)

        if self.use_rope:
            Q = Rope(Q)
            K = Rope(K)

        KT = K.transpose(-2, -1)

        QK_t = torch.matmul(Q, KT)
        QK_t = QK_t / math.sqrt(self.dh)

        if self.mask_bool == True:
            mask = torch.triu(
                torch.full(
                    (query_length, key_length),
                    float("-inf"),
                    device=QK_t.device,
                    dtype=QK_t.dtype,
                ),
                diagonal=1,
            )
            QK_t = QK_t + mask

        if key_padding_mask is not None:
            QK_t = QK_t.masked_fill(
                key_padding_mask[:, None, None, :],
                float("-inf"),
            )

        softmax_QK_t = torch.softmax(QK_t, dim=-1)
        softmax_QK_t_V = torch.matmul(softmax_QK_t, V)

        softmax_QK_t_V = softmax_QK_t_V.transpose(1, 2).contiguous()
        softmax_QK_t_V = softmax_QK_t_V.reshape(
            batch_size,
            query_length,
            self.h * self.dh,
        )
        logits = self.WO(softmax_QK_t_V)

        if query_padding_mask is not None:
            logits = logits.masked_fill(
                query_padding_mask[:, :, None],
                0.0,
            )

        return logits
