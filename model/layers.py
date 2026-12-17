"""The modern decoder building blocks: RMSNorm, RoPE, SwiGLU, causal attention.

Each docstring explains WHAT the layer computes and WHY we chose it over the
alternatives (Plan.md §2.4) — this file is part of the learning deliverable
("Docs" milestone: a fresh reader can follow it without a tour).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig


# --------------------------------------------------------------------------- #
# RMSNorm
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    """Root-mean-square normalization: y = x / sqrt(mean(x²) + eps) * g.

    Why RMSNorm instead of classic LayerNorm (T5/LLaMA lineage):
    - LayerNorm subtracts the feature mean and divides by (var + eps). Zhang &
      Sennrich (2019) showed the mean-centering contributes almost nothing —
      only the *rescaling* matters. RMSNorm keeps the rescale and drops the
      mean subtraction and the bias: one fewer reduction, one fewer parameter
      vector, same training stability.
    - We use PRE-norm placement everywhere (norm BEFORE the sublayer, residual
      untouched). With pre-norm the residual path is an identity route to the
      input, so gradients flow unattenuated through 12 blocks — that's why
      deep stacks train without LR warmup gymnastics. (Post-norm needs them.)
    - The reduction runs in fp32 explicitly: under bf16 autocast, squaring and
      summing 768 bf16 values loses precision; casting the *inputs* up keeps
      the norm exact and costs almost nothing.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # g: learnable per-feature gain, initialized to 1 (a no-op start).
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()  # fp32 reduction, see class docstring
        rms = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * rms).to(dtype) * self.weight


# --------------------------------------------------------------------------- #
# Rotary position embedding (RoPE)
# --------------------------------------------------------------------------- #
class RotaryEmbedding(nn.Module):
    """RoPE (Su et al. 2021) — encode ABSOLUTE position as a rotation so the
    attention score depends only on RELATIVE distance.

    Math, briefly:
    - Split each head's d-dim vector into d/2 feature pairs and treat each pair
      as a 2-D vector. Rotate pair i of the position-m token by angle
      m · θ_i, with θ_i = base^(-2i/d)  (low dims spin fast → local detail,
      high dims spin slowly → long-range structure).
    - The key property: rotations are orthogonal, and
        ⟨R(m) q, R(n) k⟩ = ⟨q, R(n−m) k⟩,
      so the query·key dot product — the ONLY place position enters attention —
      depends purely on the offset (n−m). No learned position table, no
      length cap baked into weights (extrapolation formula is exact), and
      empirically stronger than learned absolute embeddings at this scale.
      That's why Plan.md calls RoPE "the right one to learn".
    - Layout: we use the "half-split" (NeoX/LLaMA) convention — pair j is
      (x[j], x[j + d/2]) — which vectorizes cleanly on GPUs.
    """

    def __init__(self, head_dim: int, base: float = 10_000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE needs an even head_dim (feature pairs)"
        # inv_freq[i] = base^(-2i/head_dim), i = 0 .. head_dim/2 - 1
        inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        # persistent=False: recomputed from config on load, not stored in
        # checkpoints — keeps them small and device-agnostic.
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute per-position cos/sin tables of shape (seq_len, head_dim).

        Computed in fp32 (rotations are position bookkeeping, not learned —
        keep them precise), broadcast later over batch and heads.
        """
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        # outer product: freqs[m, i] = m · inv_freq[i]  -> the rotation angle
        freqs = torch.outer(t, self.inv_freq)
        # Duplicate angles across both halves so cos/sin align with the
        # half-split layout: pair j uses columns j and j + d/2.
        emb = torch.cat((freqs, freqs), dim=-1)          # (T, head_dim)
        return emb.cos(), emb.sin()


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate x of shape (B, T, H, D) by cos/sin of shape (T, D).

    Half-split rotation (NeoX convention): with x1 = x[..., :D/2] and
    x2 = x[..., D/2:], the j-th feature pair (x1[j], x2[j]) rotates by its own
    angle:
        out1 = x1·cos_j − x2·sin_j
        out2 = x1·sin_j + x2·cos_j
    which is exactly the 2-D rotation R(θ_j) applied per pair.

    Shape note: cos/sin carry D columns but the pair math only needs the
    first D/2 (the halves duplicate angles by construction, see
    RotaryEmbedding.cos_sin) — slice before broadcasting over (B, H, T, D/2).
    """
    half = x.shape[-1] // 2
    # (T, D/2) -> (1, 1, T, D/2): x is (B, H, T, D) — heads sit at dim 1,
    # the sequence axis we broadcast over is dim 2.
    cos = cos[None, None, :, :half]
    sin = sin[None, None, :, :half]
    x1, x2 = x[..., :half], x[..., half:]
    # reassemble halves along the last dim; RoPE applies to q AND k, never v.
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


# --------------------------------------------------------------------------- #
# SwiGLU feed-forward
# --------------------------------------------------------------------------- #
class SwiGLU(nn.Module):
    """SwiGLU FFN: y = ( SiLU(x·W_gate) ⊙ (x·W_up) ) · W_down.

    Why gated + SiLU (Shazeer 2020, "GLU Variants Improve Transformer"):
    - A plain MLP computes y = act(x·W1)·W2 — one linear route squashed by a
      FIXED nonlinearity. A gated unit computes two projections and lets one,
      SiLU(x·W_gate) — a smooth non-monotonic self-gating curve — multiply
      (⊙) the other. The gate is DATA-DEPENDENT: the network learns which
      features pass through, a strictly richer function class at the same
      activation count, and across LLM ablations it reliably lowers loss vs
      ReLU/GELU MLPs.
    - The ~2/3 hidden-dim trick: gating DOUBLES the first-layer parameters
      (W_gate + W_up instead of one W1), so the classic "4× d_model" hidden
      size would inflate the FFN. The LLaMA convention shrinks it to
      ≈ 8/3 × d_model to keep FLOPs/params on par — here rounded to 2560 per
      Plan.md. 3 matrices is why n_params counts 3·d·ffn per layer.
    - No biases: standard in modern decoder stacks (weights-only linearity
      plays fine with RMSNorm's own gain; one less thing to tune).
    """

    def __init__(self, d_model: int, hidden: int, bias: bool = False):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=bias)
        self.w_up = nn.Linear(d_model, hidden, bias=bias)
        self.w_down = nn.Linear(hidden, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# --------------------------------------------------------------------------- #
# Causal self-attention
# --------------------------------------------------------------------------- #
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE.

    Kernels (Plan.md §1 "Flash Attention 2"): we call
    `F.scaled_dot_product_attention` (SDPA), which dispatches to the
    FlashAttention-2 CUDA kernels when they're available for the current
    GPU/dtype. That gets the two things FA2 exists for:
      1. the T×T attention matrix is NEVER materialized (O(T) memory instead
         of O(T²) — at T=1024 that's ~4MB→nothing per head), and
      2. softmax + masking are fused into one memory-bound kernel pass.
    The causal mask itself is handled inside the kernel by `is_causal=True`
    (each query attends to keys at positions ≤ its own).
    train.py checks & prints the active SDPA backend at startup so the bench
    report shows which kernel family actually ran.

    RoPE is applied to q and k right after the projections (v stays
    position-agnostic — only the q·k SCORE encodes position).

    No dropout (Plan.md §2.4): with ~524k tokens per step over ~2B tokens, data
    is essentially never repeated — dropout is an anti-overfit tool we don't
    need, and it disables the fastest SDPA paths.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.n_heads = h
        self.head_dim = d // h
        # One fused qkv projection (single GEMM, better kernel utilization
        # than three separate linears) then split — standard modern layout.
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,               # (B, T, d_model)
        cos: torch.Tensor,             # (T, head_dim) from RotaryEmbedding
        sin: torch.Tensor,
    ) -> torch.Tensor:
        B, T, d = x.shape
        qkv = self.qkv(x)                                   # (B, T, 3d)
        q, k, v = qkv.split(d, dim=-1)                      # 3 × (B, T, d)
        # (B, T, d) -> (B, T, H, hd) -> (B, H, T, hd): heads become a batch
        # dim so each head runs its own attention over the token dim.
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        # SDPA: scale 1/sqrt(head_dim) is applied internally; is_causal=True
        # selects the fused causal mask (lower-triangular) inside the kernel.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # back to (B, T, d_model) and mix the heads
        y = y.transpose(1, 2).contiguous().view(B, T, d)
        return self.o_proj(y)
