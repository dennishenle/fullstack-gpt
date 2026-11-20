"""Chat formatting — the ONE place the instruction template is defined.

Why a plain-text template and not special tokens (the honest constraint):
our vocab is capped at cl100k's 100,256 MERGEABLE tokens (Plan §2.2 locked
vocab_size); the dedicated control tokens (<|im_start|> and friends) live at
IDs 100256+ and are NOT in the embedding table. Growing the vocab to add them
would mean retraining the embedding layer — not worth it for a 176M toy. So
the template is plain text the base BPE tokenizes like any other string, and
the model learns the markers as ordinary (but highly consistent) text.

The end marker `<|end|>` is load-bearing: it is trained as a TARGET (masked-in)
so the model learns to emit it, and every runtime (HF custom code, ollama
Modelfile, eval/sft_sample.py) stops generation on it. Template drift between
training and inference is the classic SFT bug — everything imports THESE
constants, so there is exactly one source of truth.

Why "### Instruction/### Response": it's the alpaca convention the training
data uses, it's unambiguous under BPE, and a 176M model has no capacity to
spare for a fancy template it must also learn.
"""

from __future__ import annotations

INSTRUCTION_HEADER = "### Instruction:\n"
RESPONSE_HEADER = "### Response:\n"
END_MARKER = "<|end|>"

# Stop sequence for inference runtimes (ollama PARAMETER stop, eval loops).
STOP_SEQUENCES = [END_MARKER]


def build_prompt(instruction: str, extra_input: str = "") -> str:
    """User-side text: header + instruction (+ optional context block)."""
    body = instruction.strip()
    if extra_input and extra_input.strip():
        body += "\n\n" + extra_input.strip()
    return f"{INSTRUCTION_HEADER}{body}\n\n{RESPONSE_HEADER}"


def build_example(instruction: str, extra_input: str, response: str) -> str:
    """Full training text: prompt + response + end marker."""
    return build_prompt(instruction, extra_input) + response.strip() + END_MARKER


def build_chat_prompt(instruction: str) -> str:
    """Inference-side prompt (what eval/sample scripts and ollama feed in)."""
    return build_prompt(instruction)


# HF / GGUF chat_template (jinja), for AutoTokenizer.apply_chat_template and
# ollama's chat API. Mirrors build_prompt/build_example byte-for-byte.
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "### Instruction:\n{{ message['content'] }}\n\n### Response:\n"
    "{% else %}"
    "{{ message['content'] }}<|end|>\n\n"
    "{% endif %}"
    "{% endfor %}"
)
