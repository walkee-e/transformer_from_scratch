"""Simplified fixed-patch Byte Latent Transformer for C5.

The existing attention, positional encoding, LayerNorm, and FFN modules are
reused. BLT is a complete encoder-decoder path: it is not followed by the
existing token-based Transformer.
"""

from dataclasses import dataclass

import torch
from torch import nn

from models.layernorm.layernorm import LayerNorm
from models.mha.mha import MHA, MHA_CrossAttention
from models.mlp.mlp import FFN
from models.positionalencoding.positionalencoding import PositionalEncoding


BYTE_VOCAB_SIZE = 256
BEGIN_ID = 256
END_ID = 257
PADDING_ID = 258
VOCAB_SIZE = 259


@dataclass
class BLTConfig:
    max_source_bytes: int = 256
    max_target_bytes: int = 256
    patch_size: int = 4
    dimension_model: int = 256
    attention_heads: int = 8
    local_encoder_blocks: int = 1
    global_transformer_blocks: int = 2
    local_decoder_blocks: int = 1
    batch_size: int = 16

    def __post_init__(self):
        if self.max_source_bytes % self.patch_size != 0:
            raise ValueError(
                "max_source_bytes must be divisible by patch_size"
            )
        if self.dimension_model % self.attention_heads != 0:
            raise ValueError(
                "dimension_model must be divisible by attention_heads"
            )

    @property
    def max_patches(self):
        return self.max_source_bytes // self.patch_size


class BLTByteBlock(nn.Module):
    """One local byte-level Transformer block."""

    def __init__(self, config):
        super().__init__()
        self.attention = MHA(
            config.batch_size,
            config.max_source_bytes,
            config.dimension_model,
            config.attention_heads,
            False,
        )
        self.norm1 = LayerNorm(config.dimension_model)
        self.norm2 = LayerNorm(config.dimension_model)
        self.ffn = FFN(config.dimension_model)

    def forward(self, x, valid):
        padding_mask = ~valid
        x = x + self.attention(
            self.norm1(x),
            key_padding_mask=padding_mask,
            query_padding_mask=padding_mask,
        )
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        x = x + self.ffn(self.norm2(x))
        return x.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class BLTPatchCrossAttention(nn.Module):
    """Aggregate only the bytes belonging to each individual patch."""

    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.attention = MHA_CrossAttention(
            config.batch_size * config.max_patches,
            config.patch_size,
            config.dimension_model,
            config.attention_heads,
            False,
        )

    def forward(self, queries, byte_hidden, byte_valid, patch_valid):
        batch_size, num_patches, dimension = queries.shape
        byte_hidden = byte_hidden.view(
            batch_size * num_patches,
            self.patch_size,
            dimension,
        )
        byte_valid = byte_valid.view(
            batch_size * num_patches,
            self.patch_size,
        )
        queries = queries.view(
            batch_size * num_patches,
            1,
            dimension,
        )

        # Avoid an all-masked softmax row for completely padded patches.
        safe_valid = byte_valid.clone()
        invalid_patch = ~patch_valid.view(-1)
        safe_valid[invalid_patch, 0] = True

        output = self.attention(
            queries,
            byte_hidden,
            key_padding_mask=~safe_valid,
        )
        output = output.view(batch_size, num_patches, dimension)
        output = queries.view(batch_size, num_patches, dimension) + output

        return output.masked_fill(
            ~patch_valid.unsqueeze(-1),
            0.0,
        )


class BLTLocalEncoder(nn.Module):
    """Encode raw source bytes and produce one latent per fixed patch."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.byte_embedding = nn.Embedding(
            VOCAB_SIZE,
            config.dimension_model,
            padding_idx=PADDING_ID,
        )
        self.position_encoding = PositionalEncoding(
            config.max_source_bytes,
            config.dimension_model,
        )
        self.blocks = nn.ModuleList(
            [BLTByteBlock(config) for _ in range(config.local_encoder_blocks)]
        )
        self.patch_attention = BLTPatchCrossAttention(config)

    def _pool(self, byte_hidden, byte_valid):
        batch_size, source_length, dimension = byte_hidden.shape
        patch_size = self.config.patch_size
        num_patches = source_length // patch_size

        byte_hidden = byte_hidden.view(
            batch_size,
            num_patches,
            patch_size,
            dimension,
        )
        byte_valid = byte_valid.view(
            batch_size,
            num_patches,
            patch_size,
        )

        valid = byte_valid.unsqueeze(-1).to(byte_hidden.dtype)
        counts = valid.sum(dim=2).clamp_min(1.0)
        pooled = (byte_hidden * valid).sum(dim=2) / counts
        patch_valid = byte_valid.any(dim=2)

        return pooled.masked_fill(
            ~patch_valid.unsqueeze(-1),
            0.0,
        ), patch_valid

    def forward(self, source_bytes):
        byte_valid = source_bytes != PADDING_ID
        byte_hidden = self.byte_embedding(source_bytes)
        byte_hidden = self.position_encoding(byte_hidden)
        byte_hidden = byte_hidden.masked_fill(
            ~byte_valid.unsqueeze(-1),
            0.0,
        )

        patch_hidden, patch_valid = self._pool(
            byte_hidden,
            byte_valid,
        )

        for block in self.blocks:
            byte_hidden = block(byte_hidden, byte_valid)
            patch_hidden = self.patch_attention(
                patch_hidden,
                byte_hidden,
                byte_valid,
                patch_valid,
            )

        return patch_hidden, patch_valid


class BLTGlobalBlock(nn.Module):
    """One Transformer block over patch representations."""

    def __init__(self, config):
        super().__init__()
        self.attention = MHA(
            config.batch_size,
            config.max_patches,
            config.dimension_model,
            config.attention_heads,
            False,
        )
        self.norm1 = LayerNorm(config.dimension_model)
        self.norm2 = LayerNorm(config.dimension_model)
        self.ffn = FFN(config.dimension_model)

    def forward(self, x, valid):
        padding_mask = ~valid
        x = x + self.attention(
            self.norm1(x),
            key_padding_mask=padding_mask,
            query_padding_mask=padding_mask,
        )
        x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        x = x + self.ffn(self.norm2(x))
        return x.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class BLTGlobalTransformer(nn.Module):
    """The main Transformer, operating on patch latents."""

    def __init__(self, config):
        super().__init__()
        self.position_encoding = PositionalEncoding(
            config.max_patches,
            config.dimension_model,
        )
        self.blocks = nn.ModuleList(
            [
                BLTGlobalBlock(config)
                for _ in range(config.global_transformer_blocks)
            ]
        )

    def forward(self, patch_hidden, patch_valid):
        patch_hidden = self.position_encoding(patch_hidden)
        patch_hidden = patch_hidden.masked_fill(
            ~patch_valid.unsqueeze(-1),
            0.0,
        )

        for block in self.blocks:
            patch_hidden = block(patch_hidden, patch_valid)

        return patch_hidden


class BLTDecoderBlock(nn.Module):
    """One local byte decoder block."""

    def __init__(self, config):
        super().__init__()
        self.self_attention = MHA(
            config.batch_size,
            config.max_target_bytes,
            config.dimension_model,
            config.attention_heads,
            True,
        )
        self.cross_attention = MHA_CrossAttention(
            config.batch_size,
            config.max_patches,
            config.dimension_model,
            config.attention_heads,
            False,
        )
        self.norm1 = LayerNorm(config.dimension_model)
        self.norm2 = LayerNorm(config.dimension_model)
        self.norm3 = LayerNorm(config.dimension_model)
        self.ffn = FFN(config.dimension_model)

    def forward(self, target_hidden, global_hidden, patch_valid):
        # The decoder receives hidden states rather than token IDs here, so
        # the caller supplies fixed-length teacher-forcing inputs. Padding
        # positions are still valid query positions for the forward pass;
        # the loss ignores their labels. The causal mask remains necessary.
        target_valid = torch.ones(
            target_hidden.shape[:2],
            dtype=torch.bool,
            device=target_hidden.device,
        )

        target_hidden = target_hidden + self.self_attention(
            self.norm1(target_hidden),
            key_padding_mask=~target_valid,
            query_padding_mask=~target_valid,
        )
        target_hidden = target_hidden + self.cross_attention(
            self.norm2(target_hidden),
            global_hidden,
            key_padding_mask=~patch_valid,
        )
        target_hidden = target_hidden + self.ffn(
            self.norm3(target_hidden),
        )
        return target_hidden


class BLTLocalDecoder(nn.Module):
    """Generate plaintext directly as raw byte IDs."""

    def __init__(self, config):
        super().__init__()
        self.byte_embedding = nn.Embedding(
            VOCAB_SIZE,
            config.dimension_model,
            padding_idx=PADDING_ID,
        )
        self.position_encoding = PositionalEncoding(
            config.max_target_bytes,
            config.dimension_model,
        )
        self.blocks = nn.ModuleList(
            [
                BLTDecoderBlock(config)
                for _ in range(config.local_decoder_blocks)
            ]
        )
        self.unembedding = nn.Linear(
            config.dimension_model,
            VOCAB_SIZE,
        )

    def forward(self, target_input, global_hidden, patch_valid):
        target_hidden = self.byte_embedding(target_input)
        target_hidden = self.position_encoding(target_hidden)

        for block in self.blocks:
            target_hidden = block(
                target_hidden,
                global_hidden,
                patch_valid,
            )

        return self.unembedding(target_hidden)


class BLTSeq2Seq(nn.Module):
    """Complete BLT path for ciphertext-to-plaintext mapping."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or BLTConfig()
        self.use_blt = True
        self.local_encoder = BLTLocalEncoder(self.config)
        self.global_transformer = BLTGlobalTransformer(self.config)
        self.local_decoder = BLTLocalDecoder(self.config)

    def encode_source(self, source_bytes):
        if source_bytes.size(1) != self.config.max_source_bytes:
            raise ValueError(
                "source_bytes has an unexpected sequence length"
            )

        patch_hidden, patch_valid = self.local_encoder(source_bytes)
        global_hidden = self.global_transformer(
            patch_hidden,
            patch_valid,
        )
        return global_hidden, patch_valid

    def forward(self, source_bytes, target_input):
        global_hidden, patch_valid = self.encode_source(source_bytes)
        return self.local_decoder(
            target_input,
            global_hidden,
            patch_valid,
        )

    @torch.no_grad()
    def generate(self, source_bytes, max_new_tokens=None):
        self.eval()

        if max_new_tokens is None:
            max_new_tokens = self.config.max_target_bytes

        global_hidden, patch_valid = self.encode_source(source_bytes)
        batch_size = source_bytes.size(0)
        generated = torch.full(
            (batch_size, 1),
            BEGIN_ID,
            dtype=torch.long,
            device=source_bytes.device,
        )
        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=source_bytes.device,
        )

        for _ in range(max_new_tokens):
            logits = self.local_decoder(
                generated,
                global_hidden,
                patch_valid,
            )
            next_byte = logits[:, -1, :].argmax(
                dim=-1,
                keepdim=True,
            )
            generated = torch.cat(
                [generated, next_byte],
                dim=1,
            )
            finished |= next_byte.squeeze(1).eq(END_ID)

            if torch.all(finished):
                break

        return generated
