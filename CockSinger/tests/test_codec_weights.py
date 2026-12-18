"""Pulling inference weights out of training checkpoints."""

import pytest

torch = pytest.importorskip("torch")

from cocksinger.codec.weights import (  # noqa: E402
    CheckpointError,
    extract_dit,
    extract_s2a,
    extract_semantic,
    extract_vae_decoder,
    fold_weight_norm,
    load_into,
)


def test_weight_norm_folds_to_the_effective_weight():
    direction = torch.randn(4, 3, 5)
    magnitude = torch.rand(4, 1, 1) + 0.5
    folded = fold_weight_norm({"conv.weight_v": direction, "conv.weight_g": magnitude})
    expected = magnitude * direction / direction.norm(dim=(1, 2), keepdim=True)
    assert set(folded) == {"conv.weight"}
    assert torch.allclose(folded["conv.weight"], expected)
    # The folded weight has the magnitude the parametrization encoded.
    assert torch.allclose(
        folded["conv.weight"].norm(dim=(1, 2), keepdim=True), magnitude, atol=1e-5
    )


def test_folding_leaves_ordinary_tensors_alone():
    folded = fold_weight_norm({"norm.weight": torch.ones(3), "b.bias": torch.zeros(3)})
    assert set(folded) == {"norm.weight", "b.bias"}


def test_a_dangling_weight_g_is_an_error():
    with pytest.raises(CheckpointError, match="no matching weight_g"):
        fold_weight_norm({"conv.weight_v": torch.randn(2, 2, 2)})


def _training_checkpoint():
    """The shape of the real thing: prefixes, an EMA copy, and unrelated submodels."""
    return {
        "state_dict": {
            "dit.module.normfeat.counts": torch.tensor([42.0]),
            "dit.module.normfeat.sum_x": torch.ones(4),
            "dit.module.model.x_proj.weight": torch.zeros(4, 4),
            "s2a_decoder.module.decoder_layers.0.input_layernorm.weight": torch.ones(8),
            "vae.decoder.layers.0.weight": torch.zeros(2),
            "hubert.encoder.weight": torch.zeros(2),
        },
        "ema": {
            "model.x_proj.weight": torch.full((4, 4), 7.0),
            "normfeat.counts": torch.tensor([1.0]),
        },
        "optimizer": {"irrelevant": True},
    }


def test_dit_extraction_prefers_ema_but_keeps_live_statistics():
    weights = extract_dit(_training_checkpoint())
    assert torch.equal(weights["model.x_proj.weight"], torch.full((4, 4), 7.0))
    # Counters are accumulated, not averaged: the live value wins over the EMA's.
    assert weights["normfeat.counts"].item() == 42.0
    assert weights["normfeat.sum_x"].shape == (4,)


def test_dit_extraction_falls_back_to_the_live_weights():
    checkpoint = _training_checkpoint()
    checkpoint["ema"] = {}
    weights = extract_dit(checkpoint)
    assert torch.equal(weights["model.x_proj.weight"], torch.zeros(4, 4))


def test_s2a_extraction_strips_both_prefixes():
    weights = extract_s2a(_training_checkpoint())
    assert set(weights) == {"decoder_layers.0.input_layernorm.weight"}


def test_semantic_extraction_finds_the_two_tensors():
    embedding, projection = extract_semantic(
        {
            "state_dict": {
                "model.vq.embedding.weight": torch.zeros(8, 2),
                "model.vq_proj_out.weight": torch.zeros(4, 2),
                "encoder_model.bestrq.anything": torch.zeros(1),
            }
        }
    )
    assert embedding.shape == (8, 2) and projection.shape == (4, 2)


def test_a_checkpoint_without_a_codebook_is_reported():
    with pytest.raises(CheckpointError, match="no semantic codebook"):
        extract_semantic({"state_dict": {"unrelated": torch.zeros(1)}})


def test_vae_extraction_strips_and_folds():
    direction = torch.randn(2, 2, 3)
    weights = extract_vae_decoder(
        {
            "state_dict": {
                "decoder.layers.0.weight_v": direction,
                "decoder.layers.0.weight_g": torch.ones(2, 1, 1),
                "decoder.layers.0.bias": torch.zeros(2),
                "encoder.layers.0.bias": torch.zeros(2),
            }
        }
    )
    assert set(weights) == {"layers.0.weight", "layers.0.bias"}


def test_missing_parameters_are_refused_rather_than_left_random():
    module = torch.nn.Linear(2, 2)
    load_into(module, dict(module.state_dict()), label="linear")
    with pytest.raises(CheckpointError, match="missing 1 parameters"):
        load_into(module, {"weight": torch.zeros(2, 2)}, label="linear")


def test_extra_parameters_are_tolerated():
    module = torch.nn.Linear(2, 2)
    weights = dict(module.state_dict())
    weights["training_only_head.weight"] = torch.zeros(3)
    load_into(module, weights, label="linear")


# --- selecting what a bundle should contain --------------------------------

def _tiny_config():
    from cocksinger.codec.decoder import CodecConfig

    return CodecConfig.from_dict(
        {
            "dit": dict(in_channels_x=4, in_channels_c=8, dim_x=16, dim_c=16, dim_y=12,
                        depth=1, num_heads=4, seq_len=16, global_cond_dim=8),
            "s2a": dict(hidden_size=8, num_layers=1, num_attention_heads=2,
                        num_key_value_heads=1, intermediate_size=16),
            "codebook_size": 16,
            "codebook_dim": 4,
            "vae": {"model": {"latent_dim": 4, "decoder": {"type": "oobleck", "config": {
                "out_channels": 2, "channels": 4, "latent_dim": 4, "c_mults": [1, 2],
                "strides": [2, 4], "use_snake": True, "final_tanh": False}}}},
        }
    )


def _full_tensors(config):
    from cocksinger.codec.dit import FlowMatchingDiT
    from cocksinger.codec.s2a import S2ADecoder
    from cocksinger.codec.vae import OobleckDecoder

    tensors = {
        "semantic.embedding": torch.zeros(16, 4),
        "semantic.proj_out.weight": torch.zeros(8, 4),
    }
    for prefix, module in (
        ("dit.", FlowMatchingDiT(config.dit)),
        ("s2a.", S2ADecoder(config.s2a)),
        ("vae.", OobleckDecoder.from_config(config.vae)),
    ):
        for key, value in module.state_dict().items():
            tensors[prefix + key] = value
    return tensors


def test_selection_keeps_everything_the_modules_need():
    from cocksinger.codec.weights import select_inference_tensors

    config = _tiny_config()
    tensors = _full_tensors(config)
    assert select_inference_tensors(tensors, config).keys() == tensors.keys()


def test_selection_drops_training_only_tensors():
    from cocksinger.codec.weights import select_inference_tensors

    config = _tiny_config()
    tensors = _full_tensors(config)
    # The representation-alignment head is trained but never built at inference.
    tensors["dit.mlp.0.weight"] = torch.zeros(4, 4)
    kept = select_inference_tensors(tensors, config)
    assert "dit.mlp.0.weight" not in kept
    assert len(kept) == len(tensors) - 1


def test_a_missing_parameter_stops_the_conversion():
    from cocksinger.codec.weights import select_inference_tensors

    config = _tiny_config()
    tensors = _full_tensors(config)
    del tensors["dit.model.x_proj.weight"]
    with pytest.raises(CheckpointError, match="dit: missing 1 parameters"):
        select_inference_tensors(tensors, config)
