"""Single-frame (static) person decoder of the older checkpoints, e.g. model_weight/8view/checkpoint_7.pt.

Same slot queries, output heads, aggregator and mask head as the temporal model; only the decoder transformer differs:
a learned position embedding per slot (1,P,D) is added to the slot queries, and each of the `depth` layers is
PreNorm self-attention over the P slots -> PreNorm cross-attention to the current frame's V*N image tokens ->
PreNorm feed-forward, each with a residual (the 4DHumans / Multi-HMR TransformerDecoder layout). No time axis: given
(B,P,T,D) queries it decodes every frame on its own, so a T-frame window gives the same result for frame t as T = 1.

Parameter names match the checkpoint: transformer.pos_embedding, transformer.transformer.layers.{i}.{0,1,2}.(norm|fn).*
"""
from __future__ import annotations

import torch
import torch.nn as nn

from multismpl.model.heads.pose_transformer_rel import FeedForward, _merge_heads, _split_heads


class _PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm, self.fn = nn.LayerNorm(dim), fn

    def forward(self, x, **kw):
        return self.fn(self.norm(x), **kw)


class _SelfAttention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads, self.scale = heads, dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim), nn.Dropout(0.0))

    def forward(self, x):
        q, k, v = (_split_heads(t, self.heads) for t in self.to_qkv(x).chunk(3, dim=-1))
        w = torch.softmax(q @ k.transpose(-1, -2) * self.scale, dim=-1)
        return self.to_out(_merge_heads(w @ v))


class _CrossAttention(nn.Module):
    def __init__(self, dim, context_dim, heads, dim_head):
        super().__init__()
        self.heads, self.scale = heads, dim_head ** -0.5
        self.to_q = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_kv = nn.Linear(context_dim, heads * dim_head * 2, bias=False)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim), nn.Dropout(0.0))

    def forward(self, x, context):
        q = _split_heads(self.to_q(x), self.heads)
        k, v = (_split_heads(t, self.heads) for t in self.to_kv(context).chunk(2, dim=-1))
        w = torch.softmax(q @ k.transpose(-1, -2) * self.scale, dim=-1)
        return self.to_out(_merge_heads(w @ v))


class _Layers(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, context_dim):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([
            _PreNorm(dim, _SelfAttention(dim, heads, dim_head)),
            _PreNorm(dim, _CrossAttention(dim, context_dim, heads, dim_head)),
            _PreNorm(dim, FeedForward(dim, mlp_dim))]) for _ in range(depth)])


class StaticMultiPersonTransformer(nn.Module):
    """Drop-in for MultiPersonRelTemporalTransformer: forward(queries (B,P,T,D), context (B,T*M,C), T, M) -> (B,P,T,D)."""

    def __init__(self, *, dim, depth, heads, dim_head, mlp_dim, context_dim, num_people):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_people, dim))
        self.transformer = _Layers(dim, depth, heads, dim_head, mlp_dim, context_dim)

    def forward(self, queries, context, *, T, M):
        B, P, _, D = queries.shape
        x = queries.permute(0, 2, 1, 3).reshape(B * T, P, D) + self.pos_embedding[:, :P].to(queries.dtype)
        ctx = context.reshape(B * T, M, -1)
        for self_attn, cross_attn, ff in self.transformer.layers:
            x = self_attn(x) + x
            x = cross_attn(x, context=ctx) + x
            x = ff(x) + x
        return x.reshape(B, T, P, D).permute(0, 2, 1, 3)


def use_static_decoder(model):
    """Replace the temporal decoder transformer of a MultiSMPL model by the static one (same sizes)."""
    dec = model.smpl_multi_query_trans_rot_head.decoder
    cfg = dec.cfg
    dec.transformer = StaticMultiPersonTransformer(
        dim=int(cfg.transformer_dim), depth=int(cfg.transformer_depth), heads=int(cfg.transformer_heads),
        dim_head=int(cfg.transformer_dim_head), mlp_dim=int(cfg.transformer_mlp_dim),
        context_dim=dec.transformer.layers[0].cross_attention.to_kv.in_features, num_people=dec.num_people)
    return model


__all__ = ['StaticMultiPersonTransformer', 'use_static_decoder']
