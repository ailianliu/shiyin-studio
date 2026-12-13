"""The inference-only Llama block used by SoulX, on PyTorch SDPA.

Matches the default 4.41.2 Llama dimensions, rotary convention, SwiGLU and
state-dict keys. SoulX uses bidirectional, not causal, attention. No token
embeddings, cache, tokenizer, Transformers installation or model hub.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class LlamaConfig:
    vocab_size: int = 0
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 1
    num_attention_heads: int = 16
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1.e-6
    use_cache: bool = False
    output_attentions: bool = False
    output_hidden_states: bool = False


class LlamaModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gradient_checkpointing = False
        self.config = config

    def post_init(self):
        # Strictly load every parameter from the official model, no reinit.
        pass


class RotaryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config.hidden_size
        self.heads = config.num_attention_heads
        self.d = c // self.heads
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            setattr(self, name, nn.Linear(c, c, bias=False))
        freq = torch.exp(-math.log(10000.)*torch.arange(0, self.d, 2).float()/self.d)
        self.register_buffer('freq', freq, persistent=False)

    def forward(self, hidden_states, attention_mask, position_ids, past_key_value,
                output_attentions, use_cache):
        if use_cache or past_key_value is not None or output_attentions:
            raise ValueError('Only non-causal full sequences are supported.')
        b, t, c = hidden_states.shape
        def split(layer):
            return layer(hidden_states).view(b, t, self.heads, self.d).transpose(1, 2)
        q, k, v = (split(layer) for layer in (self.q_proj, self.k_proj, self.v_proj))
        phase = (position_ids.float()[:,None,:,None] * self.freq.float()).repeat(1,1,1,2)
        cos, sin = phase.cos().to(q.dtype), phase.sin().to(q.dtype)
        def rotate(x):
            first, last = x.chunk(2, dim=-1)
            return x*cos + torch.cat((-last, first), dim=-1)*sin
        attn = F.scaled_dot_product_attention(rotate(q), rotate(k), v,
                                             attn_mask=attention_mask, is_causal=False)
        return self.o_proj(attn.transpose(1, 2).reshape(b,t,c)), None, None


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, m = config.hidden_size, config.intermediate_size
        self.up_proj = nn.Linear(d, m, bias=False)
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = RotaryAttention(config)
        self.mlp = SwiGLU(config)
