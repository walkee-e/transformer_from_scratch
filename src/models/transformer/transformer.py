import torch
from torch import nn

from models.embedding.embedding import Embedding, UnEmbedding
from models.positionalencoding.positionalencoding import PositionalEncoding

from models.mha.mha import MHA, MHA_CrossAttention
from models.gqa.gqa import GQA, GQA_CrossAttention
from models.mlp.mlp import FFN
from models.layernorm.layernorm import LayerNorm
from models.rmsnorm.rmsnorm import RMSNorm

class Encoder(nn.Module):
    def __init__(self, batch_size, context_size, dimension_model, attention_heads, use_gqa=False, use_rmsnorm=False, use_rope=False):
        super().__init__()
        self.b = batch_size
        self.c = context_size
        self.d = dimension_model
        self.h = attention_heads
        self.use_gqa = use_gqa
        self.use_rmsnorm = use_rmsnorm
        self.use_rope = use_rope

        if self.use_gqa:
            self.mha = GQA(self.b, self.c, self.d, self.h, False)
        else:
            self.mha = MHA(self.b, self.c, self.d, self.h, False, self.use_rope)
        if self.use_rmsnorm:
            self.layernorm1 = RMSNorm(self.d)
        else:
            self.layernorm1 = LayerNorm(self.d)
        self.ffn = FFN(self.d)
        if self.use_rmsnorm:
            self.layernorm2 = RMSNorm(self.d)
        else:
            self.layernorm2 = LayerNorm(self.d)

    def forward(self, input):
        residual1 = input
        
        mha_output = self.mha(residual1)
        residual2 = residual1 + mha_output
        
        layernorm1_output = self.layernorm1(residual2)
        
        ffn_output = self.ffn(layernorm1_output)
        residual3 = layernorm1_output + ffn_output
        
        layernorm2_output = self.layernorm2(residual3)

        return layernorm2_output


class Decoder(nn.Module):
    def __init__(self, batch_size, context_size, dimension_model, attention_heads, use_gqa=False, use_rmsnorm=False, use_rope=False):
        super().__init__()
        self.b = batch_size
        self.c = context_size
        self.d = dimension_model
        self.h = attention_heads
        self.use_gqa = use_gqa
        self.use_rmsnorm = use_rmsnorm
        self.use_rope = use_rope

        if self.use_gqa:
            self.mha = GQA(self.b, self.c, self.d, self.h, True)
        else:
            self.mha = MHA(self.b, self.c, self.d, self.h, True, self.use_rope)
        if self.use_rmsnorm:
            self.layernorm1 = RMSNorm(self.d)
        else:
            self.layernorm1 = LayerNorm(self.d)
        if self.use_gqa:
            self.crossattention_mha = GQA_CrossAttention(self.b, self.c, self.d, self.h, False)
        else:
            self.crossattention_mha = MHA_CrossAttention(self.b, self.c, self.d, self.h, False, self.use_rope)
        if self.use_rmsnorm:
            self.layernorm2 = RMSNorm(self.d)
        else:
            self.layernorm2 = LayerNorm(self.d)
        self.ffn = FFN(self.d)
        if self.use_rmsnorm:
            self.layernorm3 = RMSNorm(self.d)
        else:
            self.layernorm3 = LayerNorm(self.d)

    def forward(self, input, encoder_input):
        residual1 = input
        mha_output = self.mha(residual1)

        residual2 = residual1 + mha_output
        layernorm1_output = self.layernorm1(residual2)

        crossattention_mha_output = self.crossattention_mha(layernorm1_output, encoder_input)

        residual3 = layernorm1_output + crossattention_mha_output
        layernorm2_output = self.layernorm2(residual3)

        ffn_output = self.ffn(layernorm2_output)
        residual4 = layernorm2_output + ffn_output

        layernorm3_output = self.layernorm3(residual4)

        return layernorm3_output

class Transformer(nn.Module):
    def __init__(self, vocab_size_enc, vocab_siz_dec, batch_size, context_size, dimension_model, attention_heads, encoder_blocks, decoder_blocks, use_gqa=False, use_rmsnorm=False, use_rope=False):
        super().__init__()
        if sum(bool(flag) for flag in (use_gqa, use_rmsnorm, use_rope)) > 1:
            raise ValueError(
                "GQA, RMSNorm, and RoPE are mutually exclusive; "
                "enable at most one specialization."
            )
        self.b = batch_size
        self.c = context_size
        self.d = dimension_model
        self.h = attention_heads
        self.enc = encoder_blocks
        self.dec = decoder_blocks
        self.ve = vocab_size_enc
        self.vd = vocab_siz_dec
        self.use_gqa = use_gqa
        self.use_rmsnorm = use_rmsnorm
        self.use_rope = use_rope

        self.enc_embedding = Embedding(self.ve, self.d)
        self.dec_embedding = Embedding(self.vd, self.d)
        if self.use_rope:
            self.enc_positional_encoding = None
            self.dec_positional_encoding = None
        else:
            self.enc_positional_encoding = PositionalEncoding(self.c, self.d)
            self.dec_positional_encoding = PositionalEncoding(self.c, self.d)

        self.encoder_list = nn.ModuleList([
            Encoder(self.b, self.c, self.d, self.h, self.use_gqa, self.use_rmsnorm, self.use_rope)
            for _ in range(encoder_blocks)
        ])

        self.decoder_list = nn.ModuleList([
            Decoder(self.b, self.c, self.d, self.h, self.use_gqa, self.use_rmsnorm, self.use_rope)
            for _ in range(decoder_blocks)
        ])

        self.unembedding = UnEmbedding(self.vd, self.d)

    def encode(self, input):
        output_enc = self.enc_embedding(input)
        if not self.use_rope:
            output_enc = self.enc_positional_encoding(output_enc)

        for encoder in self.encoder_list:
            output_enc = encoder(output_enc)

        return output_enc

    def decode(self, dec_input, encoder_output):
        output_dec = self.dec_embedding(dec_input)
        if not self.use_rope:
            output_dec = self.dec_positional_encoding(output_dec)

        for decoder in self.decoder_list:
            output_dec = decoder(output_dec, encoder_output)

        return self.unembedding(output_dec)

    def forward(self, input, dec_input, inference: bool = False):
        encoder_output = self.encode(input)
        return self.decode(dec_input, encoder_output)

    @torch.no_grad()
    def generate(
        self,
        input,
        begin_id,
        end_id,
        max_new_tokens=None,
        progress=None,
    ):
        self.eval()

        max_new_tokens = (
            self.c if max_new_tokens is None else max_new_tokens
        )

        encoder_output = self.encode(input)
        batch_size = input.size(0)
        generated = torch.full(
            (batch_size, 1),
            begin_id,
            dtype=torch.long,
            device=input.device,
        )

        steps = range(max_new_tokens)
        if progress is not None:
            steps = progress(steps, desc="Generating", unit="token")

        for _ in steps:
            logits = self.decode(generated, encoder_output)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat((generated, next_token), dim=1)

            if torch.all(next_token == end_id):
                break

        return generated

        
