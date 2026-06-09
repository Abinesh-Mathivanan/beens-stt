"""
conformer.py — Conformer Block from Scratch

Architecture per block (from "Conformer: Convolution-augmented Transformer"):
    x → FF(x/2) → MHA → Conv → FF(x/2) → LayerNorm → output

where FF = Feed-Forward with half-step residual (Macaron-style).

Convolution module uses a CAUSAL depthwise conv along TIME, which is
where the t-1, t-2 ... t-(kernel_size-1) past-frame context comes from.

Shape convention throughout: (B, T, d_model)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ─────────────────────────────────────────────────────────────
# 1. Feed-Forward Module (Macaron-style)
# ─────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Two-layer MLP with SiLU activation and dropout.

        x → LayerNorm → Linear(d, 4d) → SiLU → Dropout → Linear(4d, d) → Dropout
        output = x + 0.5 * FF(x)    ← half-step residual (Macaron)

    Shapes: (B, T, d_model) → (B, T, d_model)
    """

    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model * expansion)
        self.linear2 = nn.Linear(d_model * expansion, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.linear1(x)         # (B, T, 4*d_model)
        x = self.act(x)
        x = self.dropout(x)
        x = self.linear2(x)         # (B, T, d_model)
        x = self.dropout(x)
        return residual + 0.5 * x   # half-step Macaron residual


# ─────────────────────────────────────────────────────────────
# 2. Multi-Head Attention Module
# ─────────────────────────────────────────────────────────────

class MultiHeadSelfAttention(nn.Module):
    """
    Wrapper around PyTorch's nn.MultiheadAttention with:
      - Pre-LayerNorm
      - Optional causal mask (for streaming / left-context only)
      - Optional global token at position 0

    Shape: (B, T, d_model) → (B, T, d_model)

    Global token note:
      If use_global_token=True, we treat position 0 as a "CLS"-style token
      that attends to all positions and all positions can attend to it.
      This is done by zeroing out the mask for column 0 and row 0,
      so the global token is never masked regardless of causal constraints.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        causal: bool = True,
        use_global_token: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,    # expects (B, T, d_model)
        )
        self.dropout = nn.Dropout(dropout)
        self.causal = causal
        self.use_global_token = use_global_token

    def _make_causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """
        Upper-triangular mask: position i can attend to j only if j <= i.
        True = MASKED (ignored), False = attend.
        Shape: (T, T)
        """
        mask = torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()

        if self.use_global_token:
            # Token at index 0 is "global": it can attend everywhere
            # and everyone can attend to it.
            mask[0, :] = False   # global token attends to all
            mask[:, 0] = False   # all attend to global token

        return mask

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            x        : (B, T_new, d_model)
            kv_cache : {'k': (B, T_past, d_model), 'v': (B, T_past, d_model)}
                       or None for non-streaming mode

        Returns:
            out      : (B, T_new, d_model)
            new_cache: updated kv_cache dict
        """
        residual = x
        x = self.norm(x)

        if kv_cache is not None:
            # ── Streaming / incremental mode ────────────────────────────────
            # Q comes from new frames only; K,V are concatenated with cache
            k_new = x   # will be projected inside attn, but we need raw x
            v_new = x

            if 'k' in kv_cache:
                # Concatenate past K,V context with current input
                k_full = torch.cat([kv_cache['k'], x], dim=1)  # (B, T_past+T_new, d)
                v_full = torch.cat([kv_cache['v'], x], dim=1)
            else:
                k_full = x
                v_full = x

            # No causal mask needed here: Q is new, KV is past+new (all valid)
            out, _ = self.attn(
                query=x,
                key=k_full,
                value=v_full,
                need_weights=False,
            )
            new_cache = {'k': k_full.detach(), 'v': v_full.detach()}

        else:
            # ── Full-sequence training mode ──────────────────────────────────
            T = x.shape[1]
            mask = self._make_causal_mask(T, x.device) if self.causal else None
            out, _ = self.attn(
                query=x,
                key=x,
                value=x,
                attn_mask=mask,
                need_weights=False,
            )
            # Store K,V as the projected x (approximation for cache seeding)
            new_cache = {'k': x.detach(), 'v': x.detach()}

        out = self.dropout(out)
        return residual + out, new_cache


# ─────────────────────────────────────────────────────────────
# 3. Convolution Module (the KEY streaming component)
# ─────────────────────────────────────────────────────────────

class ConvolutionModule(nn.Module):
    """
    Depthwise separable convolution along the TIME axis.

    This is where "past frame context" is controlled.

    Architecture:
        x → LayerNorm
          → Linear(d, 2d)        pointwise expand
          → GLU                  gating: splits 2d → d
          → DepthwiseConv1d(d, kernel_size, padding=kernel_size-1)
          → BatchNorm
          → SiLU
          → Linear(d, d)         pointwise project
          → Dropout
          → residual +

    CAUSAL padding:
        We pad (kernel_size - 1) zeros on the LEFT and 0 on the right.
        This ensures that position t sees only t-1, t-2, ... t-(kernel_size-1).

    How past frames are controlled:
        kernel_size = K  →  each output frame sees K-1 past frames + itself.

        Example with kernel_size=31 (common in conformer):
            frame t sees: t, t-1, t-2, ..., t-30   (31 frames total)

        To change look-back window: change kernel_size.
            kernel_size=5  → sees t, t-1, t-2, t-3, t-4

    Depthwise conv params:
        in_channels  = d_model
        out_channels = d_model
        groups       = d_model        ← depthwise (each channel separately)
        kernel_size  = K              ← controls temporal context
        padding      = K-1 (left)     ← causal: no future leakage
        bias         = False          (BatchNorm absorbs bias)

    KV cache equivalent for Conv:
        We store the last (kernel_size - 1) frames as a "conv cache".
        On each new chunk, we prepend the cache, convolve, then trim.
        This avoids recomputing past frames.
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 31,   # ← controls how many past frames are seen
        dropout: float = 0.1,
    ):
        super().__init__()
        assert (kernel_size - 1) % 2 == 0 or kernel_size % 2 == 1, \
            "kernel_size must be odd for symmetric center"
        self.kernel_size = kernel_size
        self.d_model = d_model

        self.norm = nn.LayerNorm(d_model)

        # Pointwise expand (with GLU: output is 2*d, then halved)
        self.pointwise_expand = nn.Linear(d_model, 2 * d_model)

        # Depthwise conv: each channel processed independently along time
        # Causal: left-pad (kernel_size-1) so future is never seen
        self.depthwise_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            stride=1,
            padding=0,        # we handle padding manually for streaming
            groups=d_model,   # depthwise
            bias=False,
        )

        self.batch_norm = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()

        # Pointwise project back
        self.pointwise_project = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        conv_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x          : (B, T, d_model)
            conv_cache : (B, kernel_size-1, d_model) — last K-1 frames from prior chunk
                         None for non-streaming / first chunk

        Returns:
            out        : (B, T, d_model)
            new_cache  : (B, kernel_size-1, d_model) — updated cache
        """
        residual = x
        x = self.norm(x)

        # GLU gating
        x = self.pointwise_expand(x)    # (B, T, 2*d_model)
        x = F.glu(x, dim=-1)           # (B, T, d_model)

        # Transpose for Conv1d: (B, d_model, T)
        x = x.transpose(1, 2)

        # ── Causal padding ───────────────────────────────────────────────────
        # left_pad = kernel_size - 1 zero frames (or from cache in streaming)
        left_pad = self.kernel_size - 1

        if conv_cache is not None:
            # Streaming: use stored past frames instead of zero-padding
            # conv_cache: (B, kernel_size-1, d_model) → (B, d_model, kernel_size-1)
            cache_t = conv_cache.transpose(1, 2)
            x = torch.cat([cache_t, x], dim=2)     # prepend past frames
        else:
            # Training: zero-pad on the left
            x = F.pad(x, (left_pad, 0))            # (B, d_model, T + left_pad)

        # Save new cache BEFORE convolution (last K-1 frames of padded input)
        new_cache = x[:, :, -(left_pad):].transpose(1, 2).detach()  # (B, K-1, d_model)

        # Depthwise conv (no extra padding since we already padded)
        x = self.depthwise_conv(x)                 # (B, d_model, T)

        x = self.batch_norm(x)
        x = self.act(x)

        # Transpose back: (B, T, d_model)
        x = x.transpose(1, 2)

        x = self.pointwise_project(x)              # (B, T, d_model)
        x = self.dropout(x)

        return residual + x, new_cache


# ─────────────────────────────────────────────────────────────
# 4. Full Conformer Block
# ─────────────────────────────────────────────────────────────

class ConformerBlock(nn.Module):
    """
    One Conformer block:
        FF (half-step) → MHA → Conv → FF (half-step) → LayerNorm

    All sub-modules support streaming via optional cache arguments.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        ff_expansion: int = 4,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        causal: bool = True,
        use_global_token: bool = False,
    ):
        super().__init__()
        self.ff1 = FeedForward(d_model, ff_expansion, dropout)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout, causal, use_global_token)
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
        self.ff2 = FeedForward(d_model, ff_expansion, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        attn_kv_cache: Optional[dict] = None,
        conv_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict, torch.Tensor]:
        """
        Args:
            x             : (B, T, d_model)
            attn_kv_cache : dict with keys 'k', 'v' or None
            conv_cache    : (B, kernel_size-1, d_model) or None

        Returns:
            x             : (B, T, d_model)
            new_attn_cache: updated attention KV cache
            new_conv_cache: updated conv cache
        """
        x = self.ff1(x)
        x, new_attn_cache = self.attn(x, kv_cache=attn_kv_cache)
        x, new_conv_cache = self.conv(x, conv_cache=conv_cache)
        x = self.ff2(x)
        x = self.final_norm(x)
        return x, new_attn_cache, new_conv_cache


# ─────────────────────────────────────────────────────────────
# 5. Stacked Conformer Encoder
# ─────────────────────────────────────────────────────────────

class ConformerEncoder(nn.Module):
    """
    Stack of N ConformerBlocks.

    Cache structure (per block, for streaming):
        attn_cache[i] = {'k': (B, T_past, d_model), 'v': (B, T_past, d_model)}
        conv_cache[i] = (B, kernel_size-1, d_model)
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 12,
        ff_expansion: int = 4,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        causal: bool = True,
        use_global_token: bool = False,
        use_gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.layers = nn.ModuleList([
            ConformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                ff_expansion=ff_expansion,
                conv_kernel_size=conv_kernel_size,
                dropout=dropout,
                causal=causal,
                use_global_token=use_global_token,
            )
            for _ in range(n_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            x     : (B, T, d_model)
            cache : {
                'attn': [dict_per_layer, ...],
                'conv': [tensor_per_layer, ...]
            } or None

        Returns:
            x         : (B, T, d_model)
            new_cache : updated cache dict
        """
        if cache is None:
            cache = {'attn': [None] * len(self.layers), 'conv': [None] * len(self.layers)}

        new_attn_caches = []
        new_conv_caches = []

        for i, layer in enumerate(self.layers):
            if self.use_gradient_checkpointing and self.training and cache['attn'][i] is None:
                # Gradient checkpointing: recompute activations during backward
                # instead of storing them → saves ~60% activation memory.
                # Only used during training without KV cache (cache=None means
                # non-streaming training mode).
                def create_fn(layer):
                    def fn(x):
                        out, attn_c, conv_c = layer(x, attn_kv_cache=None, conv_cache=None)
                        return out
                    return fn
                x = torch.utils.checkpoint.checkpoint(
                    create_fn(layer), x, use_reentrant=False
                )
                new_attn_caches.append({})
                new_conv_caches.append(None)
            else:
                x, new_attn, new_conv = layer(
                    x,
                    attn_kv_cache=cache['attn'][i],
                    conv_cache=cache['conv'][i],
                )
                new_attn_caches.append(new_attn)
                new_conv_caches.append(new_conv)

        new_cache = {'attn': new_attn_caches, 'conv': new_conv_caches}
        return x, new_cache