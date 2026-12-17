"""The decoder-only GPT stack (Plan.md §2.4) — pure PyTorch, config-driven.

    tokens → wte (embedding)
           → N × Block [ RMSNorm → RoPE-attn → +residual,
                         RMSNorm → SwiGLU   → +residual ]
           → RMSNorm → lm_head → logits

Why WEIGHT TYING (Press & Wolf 2017): the input embedding maps a one-hot token
to a vector; the LM head maps a vector back to a score per token. They are the
two directions of the same map ("token space <-> residual space"), so we share
ONE matrix. That (a) deletes vocab_size × d_model = 77M params here — ~40% of
the whole model — (b) anchors both views of token space so they can't drift
apart during training, and (c) matches or beats untied at this scale (untied
mostly wins only when embeddings are pretrained/frozen separately).

No `nanogpt`-copy-without-reading (Plan.md §2.4): every piece of this file is
wired by hand from model/layers.py — this IS the learning surface.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig
from model.layers import CausalSelfAttention, RotaryEmbedding, RMSNorm, SwiGLU


def autocast(device: torch.device):
    """bf16 autocast for every forward pass (train, SFT, eval) — CUDA only.
    CPU bf16 kernels are emulated on many CPUs (~250x slower measured on an
    M-series Mac), and CPU runs are smoke tests, so they stay fp32."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda")


class Block(nn.Module):
    """One pre-norm transformer block (attn + FFN with residual connections).

    The residual stream is the "shared bus": both sublayers READ the stream,
    compute a delta, and ADD it back. Pre-norm means each sublayer normalizes
    its own input first — the stream itself is never renormalized mid-network,
    keeping the identity path clean (see RMSNorm docstring in layers.py).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # Residual form x = x + f(norm(x)): the "+ x" is the identity path
        # that keeps gradients alive through 12 blocks (see Block docstring).
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.ffn(self.ln2(x))
        return x


class GPT(nn.Module):
    """Decoder-only GPT with RoPE, SwiGLU, RMSNorm, tied LM head."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        cfg.head_dim  # triggers the divisibility assert early, not mid-forward

        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = RMSNorm(cfg.d_model)

        # LM head: identity module when tied — logits are literally
        # wte(x); we keep this indirection so untied is a config flip away.
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight  # <- THE tying line

        # ------------------------------------------------------------------ #
        # Init (GPT-2 convention): weights ~ N(0, 0.02²), BUT the OUTPUT
        # projection of every residual sublayer (attn o_proj, ffn w_down)
        # scaled by 1/sqrt(2·n_layers). Why: each block ADDS two roughly
        # independent deltas to the stream; without downscaling, the stream
        # variance grows ~linearly with depth and the final RMSNorm has to
        # undo an increasingly extreme scale — early training gets unstable.
        # The sqrt(2·L) keeps the stream's variance ~constant at init
        # (a so-called "variance-preserving" init).
        # ------------------------------------------------------------------ #
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith(("attn.o_proj.weight", "ffn.w_down.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

        # Gradient checkpointing: recompute block activations during backward
        # instead of storing them (Plan.md §2.5). Costs ~30% extra compute, buys
        # ~n_layers× the activation memory back -> bigger micro-batches, which
        # the bench (M3) uses to push tokens/sec.
        self.grad_checkpointing = cfg.grad_checkpointing

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """GPT-2-style normal init for linears/embeddings."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
        reduction: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (B, T) token IDs, targets: (B, T) next-token IDs (or None).

        Returns (logits (B, T, V), scalar loss). Loss is the mean cross-entropy
        over ALL positions: position t is graded on predicting targets[t] from
        tokens <= t (the dataloader already shifted by one — data/loader.py).

        ignore_index: positions where targets == ignore_index are excluded
        from the loss AND its mean. Pretraining never sets it (harmless
        default); SFT (train_sft.py) masks the prompt tokens with -100 so the
        model is graded only on assistant text — the whole point of SFT.

        reduction="sum" returns the summed loss, for callers that average by
        token count across several batches (eval, SFT grad accumulation).
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, (
            f"sequence length {T} exceeds block_size {self.cfg.block_size}"
        )

        x = self.wte(idx)  # (B, T, d_model)
        cos, sin = self.rope.cos_sin(T, idx.device)

        for block in self.blocks:
            if self.grad_checkpointing and self.training:
                # torch.utils.checkpoint wraps the block call: forward runs
                # normally, activations are NOT stored; backward re-runs the
                # forward to recompute them. Enabled only in training mode
                # (eval/inference never needs it).
                x = torch.utils.checkpoint.checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size); tied -> wte(x)

        loss = None
        if targets is not None:
            # .reshape (not .view): targets is a shifted SLICE of the batch
            # tensor, hence non-contiguous — view() would refuse it.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1).long(),
                ignore_index=ignore_index,
                reduction=reduction,
            )
        return logits, loss

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 50,
    ) -> torch.Tensor:
        """Autoregressive sampling: append max_new_tokens IDs to idx.

        No KV cache — deliberate: at block_size 1024 and 12 layers a full
        forward is milliseconds on the 5090, and a cache would triple the
        attention code for no user-visible gain in the Space. (A real serving
        stack needs one; that's out of scope for Plan.md §6.)

        temperature < 1 sharpens the softmax (safer text), > 1 flattens it
        (more risk); top_k keeps only the k most likely tokens before the
        softmax so a long tail can never win a sample.
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]     # crop to context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # (B, V)
            if top_k is not None:
                kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx
