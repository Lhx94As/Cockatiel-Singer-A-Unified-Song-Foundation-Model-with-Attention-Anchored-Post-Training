"""Assembling the codec: windowing, output length, and loading a bundle."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from cocksinger.codec.base import CodecUnavailable  # noqa: E402
from cocksinger.codec.decoder import (  # noqa: E402
    BUNDLE_NAME,
    CONFIG_NAME,
    CodecConfig,
    MusicCodecDecoder,
)
from cocksinger.codec.dit import DiTConfig, FlowMatchingDiT  # noqa: E402
from cocksinger.codec.quantizer import SemanticCodebook  # noqa: E402
from cocksinger.codec.s2a import S2AConfig, S2ADecoder  # noqa: E402
from cocksinger.codec.vae import OobleckDecoder  # noqa: E402

TINY = {
    "dit": dict(in_channels_x=4, in_channels_c=8, dim_x=16, dim_c=16, dim_y=12,
                depth=1, num_heads=4, seq_len=16, global_cond_dim=8),
    "s2a": dict(hidden_size=8, num_layers=1, num_attention_heads=2,
                num_key_value_heads=1, intermediate_size=16),
    "codebook_size": 16,
    "codebook_dim": 4,
    "vae": {
        "model": {
            "latent_dim": 4,
            "decoder": {
                "type": "oobleck",
                "config": {"out_channels": 2, "channels": 4, "latent_dim": 4,
                           "c_mults": [1, 2], "strides": [2, 4], "use_snake": True,
                           "final_tanh": False},
            },
        }
    },
}


def _tiny_parts(config: CodecConfig):
    semantic = SemanticCodebook(
        codebook_size=config.codebook_size,
        codebook_dim=config.codebook_dim,
        hidden_size=config.dit.in_channels_c,
    )
    return (
        semantic,
        S2ADecoder(config.s2a),
        FlowMatchingDiT(config.dit),
        OobleckDecoder.from_config(config.vae),
    )


@pytest.fixture
def decoder():
    config = CodecConfig.from_dict(TINY)
    semantic, s2a, dit, vae = _tiny_parts(config)
    return MusicCodecDecoder(
        semantic, s2a, dit, vae,
        device="cpu", steps=2, window_seconds=0.4, autocast_dtype=None, seed=7,
    )


def test_output_rate_follows_the_autoencoder(decoder):
    assert decoder.samples_per_code == 8  # 2 * 4
    assert decoder.sample_rate == 8 * 25


def test_short_input_decodes_to_exactly_its_own_duration(decoder):
    # Three codes is far shorter than the window; the plan tiles it up and the
    # result is trimmed back, so the padding never lengthens the output.
    audio = decoder.decode([1, 2, 3])
    assert audio.shape == (2, 3 * decoder.samples_per_code)


def test_input_spanning_several_windows(decoder):
    codes = list(range(16)) * 3  # 48 codes over a 10-frame window
    audio = decoder.decode(codes)
    assert audio.shape == (2, len(codes) * decoder.samples_per_code)
    assert torch.isfinite(audio).all()


def test_decoding_is_reproducible_for_a_seed(decoder):
    codes = [1, 2, 3, 4, 5]
    assert torch.equal(decoder.decode(codes), decoder.decode(codes))


def test_an_empty_sequence_is_refused(decoder):
    with pytest.raises(ValueError, match="empty code sequence"):
        decoder.decode([])


def test_bundle_round_trip(tmp_path):
    config = CodecConfig.from_dict(TINY)
    semantic, s2a, dit, vae = _tiny_parts(config)
    tensors = {}
    tensors["semantic.embedding"] = semantic.embedding.detach().clone()
    tensors["semantic.proj_out.weight"] = semantic.proj_out.weight.detach().clone()
    for prefix, module in (("s2a.", s2a), ("dit.", dit), ("vae.", vae)):
        for key, value in module.state_dict().items():
            tensors[prefix + key] = value.detach().contiguous().clone()

    from safetensors.torch import save_file

    save_file(tensors, str(tmp_path / BUNDLE_NAME))
    (tmp_path / CONFIG_NAME).write_text(json.dumps(config.to_dict()), encoding="utf-8")

    loaded = MusicCodecDecoder.from_pretrained(tmp_path, device="cpu", window_seconds=0.4)
    assert loaded.samples_per_code == 8
    assert torch.equal(loaded.semantic.embedding, semantic.embedding)
    assert torch.equal(
        loaded.dit.model.x_proj.weight, dit.model.x_proj.weight
    )


def test_a_directory_that_is_neither_layout(tmp_path):
    with pytest.raises(CodecUnavailable, match="neither a released codec bundle"):
        MusicCodecDecoder.from_pretrained(tmp_path)


def test_a_training_checkout_with_missing_files(tmp_path):
    (tmp_path / "ckpts").mkdir()
    with pytest.raises(CodecUnavailable, match="dit"):
        MusicCodecDecoder.from_pretrained(tmp_path)


def test_config_round_trips_through_a_dict():
    config = CodecConfig.from_dict(TINY)
    again = CodecConfig.from_dict(config.to_dict())
    assert again.dit == config.dit and again.s2a == config.s2a
    assert again.codebook_size == 16


def test_default_config_matches_the_released_geometry():
    config = CodecConfig.default()
    assert config.dit == DiTConfig()
    assert config.s2a == S2AConfig()
    assert (config.dit.depth, config.dit.dim_x, config.dit.num_heads) == (32, 1024, 16)
