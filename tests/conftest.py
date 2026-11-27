import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

WORDS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<user>",
    "<assistant>",
    "<nothink>",
    *"abcdefgh",
    *"ABC",  # the judge's answer letters
]
# Mirrors real templates: BOS is part of the template, and kwargs can change the prompt.
TEMPLATE = (
    "<bos>{% for m in messages %} <user> {{ m.content }}{% endfor %}"
    "{% if enable_thinking is defined and not enable_thinking %} <nothink>{% endif %}"
    " <assistant>"
)


@pytest.fixture(scope="module")
def tiny_lm():
    """A random 2-layer Qwen3 and a word-level tokenizer, built offline."""
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # Like real tokenizers, plain encoding adds BOS; callers must not add a second one.
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        padding_side="right",  # callers must switch to left padding themselves
        chat_template=TEMPLATE,
    )
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(WORDS),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return Qwen3ForCausalLM(config).eval(), tokenizer
