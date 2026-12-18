"""End-to-end exercise of the paired-CFG loop on a tiny randomly-initialized model.

The audio is meaningless -- the point is that the decoding machinery holds
together: left padding, position ids, the KV cache across steps, one sample per
song broadcast to both branches, per-song budgets, and the legal vocabulary.
"""

import zlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from cocksinger.backends.hf import GenerationConfig, HFGenerator  # noqa: E402
from cocksinger.constants import (  # noqa: E402
    CODEBOOK_SIZE,
    CONTEXT_TOKENS,
    MUSIC_VOCAB_START_ID,
    VOCAB_SIZE,
)
from cocksinger.modeling import Qwen3MusicSplitConfig, Qwen3MusicSplitForCausalLM  # noqa: E402
from cocksinger.request import SongRequest  # noqa: E402


class StubTokenizer:
    """Stand-in that maps each word to a stable text-vocabulary id.

    ``hash()`` is salted per process, so it cannot be used here: the model is
    built once from a fixed seed and the prompts have to be the same on every
    run for these assertions to mean anything.
    """

    def encode(self, text, add_special_tokens=False):
        return [(zlib.crc32(word.encode()) % 150000) + 100 for word in text.split()] or [100]


@pytest.fixture(scope="module")
def generator():
    torch.manual_seed(0)
    config = Qwen3MusicSplitConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=CONTEXT_TOKENS,
        tie_word_embeddings=True,
    )
    model = Qwen3MusicSplitForCausalLM(config).eval()
    return HFGenerator(model, StubTokenizer())


def test_split_embedding_is_separate_from_the_tied_head(generator):
    embedding = generator.model.model.embed_tokens
    # The music table covers BOS/EOS/PAD, the codebook and the section tokens.
    assert embedding.music_input.weight.shape[0] == VOCAB_SIZE - MUSIC_VOCAB_START_ID
    assert generator.model.lm_head.weight.data_ptr() == embedding.shared.weight.data_ptr()
    assert embedding.music_input.weight.data_ptr() != embedding.shared.weight.data_ptr()


def test_generation_produces_codes_in_range(generator):
    requests = [
        SongRequest(id="a", tags="dream pop", lyrics="[Verse]\nfirst line", seed=1),
        SongRequest(id="b", tags="techno", lyrics="[Chorus]\nsecond line here", seed=2),
    ]
    results = generator.generate(requests, GenerationConfig(max_new_tokens=6, cfg_scale=1.5))

    assert [r.id for r in results] == ["a", "b"]
    for result in results:
        assert 0 < len(result.codes) <= 6
        assert all(0 <= code < CODEBOOK_SIZE for code in result.codes)
        assert result.prompt_tokens > 0
        assert result.metadata["backend"] == "transformers"


def test_the_same_seed_reproduces_the_same_song(generator):
    request = SongRequest(id="a", tags="dream pop", lyrics="[Verse]\nfirst line", seed=7)
    config = GenerationConfig(max_new_tokens=8)
    first = generator.generate([request], config)[0]
    second = generator.generate([request], config)[0]
    assert first.codes == second.codes


def test_different_seeds_diverge(generator):
    config = GenerationConfig(max_new_tokens=16)
    a = generator.generate([SongRequest(id="a", tags="folk", lyrics="la", seed=11)], config)[0]
    b = generator.generate([SongRequest(id="a", tags="folk", lyrics="la", seed=12)], config)[0]
    assert a.codes != b.codes


def test_both_branches_are_blended_at_the_configured_scale(generator, monkeypatch):
    """Guidance is applied at every step, to two genuinely different branches.

    Asserting on sampled codes would not work here: an untrained model's
    distribution over 32769 codes is nearly uniform, so guidance shifts it
    without reliably moving the draw.  Watch the blend itself instead.
    """
    import cocksinger.backends.hf as backend

    calls = []
    original = backend.apply_cfg

    def spy(conditional, unconditional, scale):
        calls.append((scale, bool(torch.equal(conditional, unconditional))))
        return original(conditional, unconditional, scale)

    monkeypatch.setattr(backend, "apply_cfg", spy)
    request = SongRequest(id="a", tags="orchestral swell", lyrics="[Verse]\nrise", seed=3)
    generator.generate([request], GenerationConfig(max_new_tokens=6, cfg_scale=2.5))

    assert len(calls) == 6
    assert {scale for scale, _ in calls} == {2.5}
    # The conditional and unconditional branches see different prompts, so their
    # logits must differ -- if they were equal, guidance would be a no-op.
    assert not any(identical for _, identical in calls)


def test_a_prompt_that_fills_the_context_is_refused(generator):
    request = SongRequest(id="long", tags="x " * 20000, lyrics="y", seed=1)
    with pytest.raises(ValueError, match="no room"):
        generator.generate([request], GenerationConfig(max_new_tokens=4))


def test_static_cache_matches_dynamic_cache_with_padding(generator, monkeypatch):
    from cocksinger.backends.cache import BucketedStaticCache

    # Exercise transitions between several attention buckets during decoding.
    monkeypatch.setattr(BucketedStaticCache, "block_size", 4)
    requests = [
        SongRequest(id="long", tags="warm piano and guitar", lyrics="[Verse]\nA longer line", seed=1),
        SongRequest(id="short", tags="folk", seed=2),
    ]
    dynamic = generator.generate(requests, GenerationConfig(
        max_new_tokens=10, temperature=0, cache_implementation="dynamic"
    ))
    static = generator.generate(requests, GenerationConfig(
        max_new_tokens=10, temperature=0, cache_implementation="static"
    ))
    assert [r.response_ids for r in dynamic] == [r.response_ids for r in static]
    assert all(r.metadata["cache_implementation"] == "static" for r in static)
