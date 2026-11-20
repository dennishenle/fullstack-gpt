"""Self-contained transformers modeling file for fullstack-gpt (Plan.md §2.7).

This file MIRRORS model/{layers,gpt}.py — deliberately self-contained
(NO imports from the training package), because at deploy time it is loaded
from the Hub repo by `AutoModelForCausalLM.from_pretrained(...,
trust_remote_code=True)`, where `model/` doesn't exist. The math and the
"why" docstrings live in the training-side files; here every module NAME is
kept identical to the training model (wte, blocks.N.attn.qkv, ...) so
export.py can copy weights 1:1 with zero state-dict surgery, and it verifies
the mirror numerically (same logits) before pushing.

Supported: causal LM forward (labels -> loss), naive generate (no KV cache —
same tradeoff as the training-side generate, documented there).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    # Local dev: run inside the repo, hf/ is a package.
    from .config import FullstackGPTConfig
except ImportError:  # trust_remote_code: transformers loads all remote files
    # into one synthetic package, where config.py sits beside this file.
    from config import FullstackGPTConfig  # type: ignore[no-redef]


class RMSNorm(nn.Module):
    """RMSNorm in fp32 (see model/layers.py for the full rationale)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return x32.to(dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE, half-split layout (see model/layers.py for the math)."""

    def __init__(self, head_dim: int, base: float = 10_000.0):
        super().__init__()
        inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, seq_len, device):
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def apply_rotary_emb(x, cos, sin):
    # mirrors model/layers.py: pair math needs only the first head_dim/2
    # angle columns; x is (B, H, T, D) so the sequence axis is dim 2.
    half = x.shape[-1] // 2
    cos, sin = cos[None, None, :, :half], sin[None, None, :, :half]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class SwiGLU(nn.Module):
    """Gated FFN (see model/layers.py for why it beats plain MLPs)."""

    def __init__(self, d_model, hidden):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class CausalSelfAttention(nn.Module):
    """Multi-head causal attention via SDPA (FlashAttention-2 kernels)."""

    def __init__(self, cfg):
        super().__init__()
        d, h = cfg.d_model, cfg.n_heads
        self.n_heads, self.head_dim = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, d))


class Block(nn.Module):
    """Pre-norm block, names identical to the training-side model."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.ffn(self.ln2(x))
        return x


class FullstackGPTPreTrainedModel(PreTrainedModel):
    config_class = FullstackGPTConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = False
    # Names that are ABSENT from checkpoints on purpose (weight tying —
    # see train.py save_checkpoint). v5 wants a {target: source} MAPPING
    # (v4 used a list — this is a breaking change in remote-code files):
    # the loader then knows lm_head.weight is expected-missing and re-ties
    # it to wte.weight instead of materializing a freshly-RANDOM head
    # (caught by export.py's data_ptr verification).
    _tied_weights_keys = {"lm_head.weight": "wte.weight"}

    def _init_weights(self, module):
        """Init is irrelevant at load time (weights come from safetensors),
        but keep the GPT-2 convention for consistency with the training side."""
        std = 0.02
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)


class FullstackGPTForCausalLM(FullstackGPTPreTrainedModel):
    """The Hub-facing model: same stack as model/gpt.py, HF interfaces added."""

    def __init__(self, config: FullstackGPTConfig):
        super().__init__(config)
        self.config = config
        self.block_size = config.block_size

        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config.d_model // config.n_heads, config.rope_theta)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.ln_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Tie EXPLICITLY (same line as model/gpt.py), not only via
        # transformers' _tie_weights hooks: those fire reliably in
        # from_pretrained, but NOT when the model is constructed directly
        # (which hf/export.py does for the mirror check — an untied head
        # there silently stays at random init and the mirror test fails).
        # post_init's own tying then becomes a no-op (already the same tensor).
        if config.tie_word_embeddings:
            self.lm_head.weight = self.wte.weight
        self.post_init()

    # --- weight tying plumbing (transformers convention) ------------------- #
    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, value):
        self.wte = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    # --- forward ------------------------------------------------------------- #
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask=None,  # accepted+ignored: causal masks itself, no padding at serving
        labels: torch.Tensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        B, T = input_ids.shape
        T = min(T, self.block_size)
        idx = input_ids[:, -self.block_size:]

        x = self.wte(idx)
        cos, sin = self.rope.cos_sin(T, idx.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if labels is not None:
            # shift inside (HF convention): labels ARE the input tokens
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    # --- naive generation (no KV cache; see model/gpt.py for the tradeoff) --- #
    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=100, temperature=0.8, top_k=50, do_sample=True):
        for _ in range(max_new_tokens):
            logits = self(input_ids[:, -self.block_size:]).logits[:, -1, :]
            if do_sample:
                logits = logits / max(temperature, 1e-6)
                if top_k:
                    kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                next_id = torch.multinomial(F.softmax(logits, -1), 1)
            else:
                next_id = logits.argmax(-1, keepdim=True)
            input_ids = torch.cat((input_ids, next_id), dim=1)
        return input_ids
