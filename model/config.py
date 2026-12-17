"""ModelConfig — one dataclass, driven by configs/train.yaml (Plan.md §2.4).

Everything that defines the *architecture* lives here so that:
- train/eval scripts construct identical models from the same YAML,
- the HF deploy bridge (hf/) can map it 1:1 into a transformers-style config
  (Plan.md §2.4: "model.config exported so it maps 1:1 to a HF-style config"),
- resizing the model is a YAML edit, never a code edit (Plan.md §5: the
  config is the ONLY lever if the 30-step bench says we're too slow).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class ModelConfig:
    """All architecture knobs. Defaults mirror configs/train.yaml."""

    vocab_size: int = 100_256   # tiktoken cl100k_base n_vocab (Plan.md §2.2)
    block_size: int = 1024       # max context length
    n_layers: int = 12           # transformer blocks
    d_model: int = 768           # residual stream width
    n_heads: int = 12            # head_dim = d_model // n_heads = 64
    ffn_hidden: int = 2560       # SwiGLU hidden dim (~10/3 × d_model)
    rope_theta: float = 10_000.0  # RoPE base frequency (see model/layers.py)
    dropout: float = 0.0         # 0.0 in the single-pass web-scale regime
    tie_weights: bool = True     # LM head shares the embedding matrix
    attn_impl: str = "sdpa"      # "sdpa" = FlashAttention-2 via torch SDPA
    grad_checkpointing: bool = False  # recompute block activations in backward

    # Knobs that change how the model RUNS, not what its weights mean: a
    # checkpoint loads into a model whatever these were when it was saved.
    RUNTIME_FIELDS = ("dropout", "attn_impl", "grad_checkpointing")

    # ------------------------------------------------------------------ #
    # Derived properties
    # ------------------------------------------------------------------ #

    @property
    def head_dim(self) -> int:
        """Per-head dimension. Asserts clean divisibility at model build time."""
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must divide evenly by n_heads ({self.n_heads})"
        )
        return self.d_model // self.n_heads

    @property
    def n_params(self) -> int:
        """Exact parameter count (ties counted once), for logs and sanity checks.

        Breakdown:
          - token embedding: vocab_size × d_model   (LM head is TIED to it)
          - per layer, attention: 4 × d_model²      (q, k, v, o projections)
          - per layer, SwiGLU: 3 × d_model × ffn_hidden (w_gate, w_up, w_down)
          - RMSNorm weights are negligible (2 × d_model per block + final).
        """
        emb = self.vocab_size * self.d_model
        per_layer = 4 * self.d_model**2 + 3 * self.d_model * self.ffn_hidden
        return emb + self.n_layers * per_layer + (self.n_layers * 2 + 1) * self.d_model

    # ------------------------------------------------------------------ #
    # (De)serialization — YAML dict <-> dataclass, ignoring unknown keys
    # ------------------------------------------------------------------ #

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        """Build from the `model:` section of train.yaml; unknown keys ignored
        so the YAML can carry comments/extras without breaking parsing."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict:
        """Plain dict (JSON/YAML-safe) — the shape the HF config mirrors 1:1."""
        return asdict(self)

    def architecture(self) -> dict:
        """The fields that define the weight shapes and their meaning — what
        must match between a checkpoint and the model it is loaded into."""
        return {k: v for k, v in asdict(self).items() if k not in self.RUNTIME_FIELDS}
