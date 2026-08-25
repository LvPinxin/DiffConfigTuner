import pytest

from diffconfig.scheduler_factory import apply_attention


class TransformerOnlyPipe:
    transformer = object()


def test_vanilla_attention_defaults_for_transformer_only_pipeline():
    apply_attention(TransformerOnlyPipe(), "vanilla")


def test_sdpa_attention_still_requires_supported_backend():
    with pytest.raises(RuntimeError, match="sdpa attention is not supported"):
        apply_attention(TransformerOnlyPipe(), "sdpa")
