"""HF-style config for the deploy bridge (Plan.md §2.7).

Mirrors model/config.py's ModelConfig 1:1 (Plan.md §2.4: "model.config exported
so it maps 1:1 to a HF-style config at deploy"). The only renames are
HF conventions: `tie_weights` -> `tie_word_embeddings` (the flag
transformers' _tie_weights machinery reads) and `block_size` -> kept as-is
plus aliased to max_position_embeddings for tools that expect it.
"""

from __future__ import annotations

from transformers import PretrainedConfig


class FullstackGPTConfig(PretrainedConfig):
    """transformers-side config for a fullstack-gpt checkpoint."""

    model_type = "fullstack_gpt"

    def __init__(
        self,
        vocab_size: int = 100_256,
        block_size: int = 1024,
        n_layers: int = 12,
        d_model: int = 768,
        n_heads: int = 12,
        ffn_hidden: int = 2560,
        rope_theta: float = 10_000.0,
        dropout: float = 0.0,
        tie_weights: bool = True,
        attn_impl: str = "sdpa",
        grad_checkpointing: bool = False,  # serving never checkpoints
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.max_position_embeddings = block_size  # HF convention alias
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.ffn_hidden = ffn_hidden
        self.rope_theta = rope_theta
        self.dropout = dropout
        self.attn_impl = attn_impl
        self.grad_checkpointing = grad_checkpointing
        # Map our flag onto transformers' weight-tying switch — via
        # setdefault, NOT an explicit kwarg: a reloaded config.json contains
        # BOTH `tie_weights` and the already-mapped `tie_word_embeddings`,
        # and passing the latter twice is a TypeError.
        kwargs.setdefault("tie_word_embeddings", tie_weights)
        super().__init__(**kwargs)


def from_model_config(model_cfg) -> FullstackGPTConfig:
    """ModelConfig (training side) -> FullstackGPTConfig (Hub side)."""
    return FullstackGPTConfig(**model_cfg.to_dict())
