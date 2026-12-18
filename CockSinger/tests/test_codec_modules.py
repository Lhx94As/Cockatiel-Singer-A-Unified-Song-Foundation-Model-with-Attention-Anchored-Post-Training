"""The codec's four stages, at toy scale.

Shapes, determinism and the few formulas that are easy to get subtly wrong:
the Snake activation, rotary phase, the flow-matching schedule, and guidance.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from cocksinger.codec.dit import (  # noqa: E402
    DiTConfig,
    FlowMatchingDiT,
    LatentNormalizer,
    TimestepEmbedder,
)
from cocksinger.codec.quantizer import SemanticCodebook  # noqa: E402
from cocksinger.codec.s2a import S2AConfig, S2ADecoder  # noqa: E402
from cocksinger.codec.vae import OobleckDecoder, SnakeBeta  # noqa: E402

# --- codebook --------------------------------------------------------------

def test_codebook_lookup_and_projection():
    codebook = SemanticCodebook(codebook_size=16, codebook_dim=4, hidden_size=8)
    out = codebook(torch.tensor([[0, 1, 2, 3]]))
    assert out.shape == (1, 8, 4)


def test_codebook_accepts_a_single_stream_axis():
    codebook = SemanticCodebook(codebook_size=16, codebook_dim=4, hidden_size=8)
    flat = codebook(torch.tensor([[0, 1]]))
    nested = codebook(torch.tensor([[[0, 1]]]))
    assert torch.equal(flat, nested)
    with pytest.raises(ValueError, match="single codebook"):
        codebook(torch.zeros(1, 2, 4, dtype=torch.long))


def test_out_of_range_codes_are_rejected():
    codebook = SemanticCodebook(codebook_size=16, codebook_dim=4, hidden_size=8)
    with pytest.raises(ValueError, match=r"\[0, 16\)"):
        codebook(torch.tensor([[16]]))


def test_loading_the_wrong_shaped_codebook_fails():
    codebook = SemanticCodebook(codebook_size=16, codebook_dim=4, hidden_size=8)
    with pytest.raises(ValueError, match="codebook is"):
        codebook.load_tensors(torch.zeros(16, 8), torch.zeros(8, 4))


# --- semantic to acoustic --------------------------------------------------

def _tiny_s2a() -> S2ADecoder:
    return S2ADecoder(
        S2AConfig(hidden_size=16, num_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, intermediate_size=32)
    ).eval()


def test_s2a_preserves_shape():
    decoder = _tiny_s2a()
    x = torch.randn(2, 16, 9)
    assert decoder(x).shape == x.shape


def test_s2a_residual_adds_its_prediction():
    decoder = _tiny_s2a()
    x = torch.randn(1, 16, 5)
    with torch.no_grad():
        assert torch.allclose(decoder.refine(x), x + decoder(x), atol=1e-6)


def test_s2a_attention_is_causal():
    """A later frame must not change an earlier one."""
    decoder = _tiny_s2a()
    x = torch.randn(1, 16, 8)
    changed = x.clone()
    changed[:, :, 5:] += 3.0
    with torch.no_grad():
        before, after = decoder(x), decoder(changed)
    assert torch.allclose(before[:, :, :5], after[:, :, :5], atol=1e-5)
    assert not torch.allclose(before[:, :, 5:], after[:, :, 5:], atol=1e-5)


# --- diffusion transformer -------------------------------------------------

def _tiny_dit_config(**overrides) -> DiTConfig:
    base = dict(in_channels_x=4, in_channels_c=8, dim_x=16, dim_c=16, dim_y=12,
                depth=2, num_heads=4, seq_len=16, global_cond_dim=8)
    base.update(overrides)
    return DiTConfig(**base)


def test_timestep_embedding_is_cos_then_sin():
    t = torch.tensor([0.5])
    embedding = TimestepEmbedder.frequencies(t, 8)
    half = 4
    scales = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
    assert torch.allclose(embedding[0, :half], torch.cos(0.5 * scales), atol=1e-6)
    assert torch.allclose(embedding[0, half:], torch.sin(0.5 * scales), atol=1e-6)


def test_backbone_returns_a_velocity_field_shaped_like_the_latents():
    dit = FlowMatchingDiT(_tiny_dit_config()).eval()
    x = torch.randn(2, 4, 10)
    c = torch.randn(2, 8, 10)
    with torch.no_grad():
        velocity = dit.model(x, c, torch.rand(2), c.mean(dim=2))
    assert velocity.shape == x.shape


def test_sampling_is_reproducible_and_seed_sensitive():
    dit = FlowMatchingDiT(_tiny_dit_config()).eval()
    c = torch.randn(1, 8, 10)

    def run(seed):
        generator = torch.Generator().manual_seed(seed)
        return dit.sample(c, steps=3, cfg_scale=1.5, generator=generator)

    assert torch.equal(run(1), run(1))
    assert not torch.equal(run(1), run(2))


def test_the_schedule_covers_zero_to_one():
    schedule = FlowMatchingDiT.schedule(8, rho=1.0, device="cpu", dtype=torch.float32)
    assert schedule.shape == (9,)
    assert schedule[0] == 0 and schedule[-1] == 1
    assert torch.all(schedule.diff() > 0)


def test_rho_above_one_bunches_steps_near_the_end():
    linear = FlowMatchingDiT.schedule(8, rho=1.0, device="cpu", dtype=torch.float32)
    warped = FlowMatchingDiT.schedule(8, rho=3.0, device="cpu", dtype=torch.float32)
    # Warped time runs ahead, so the remaining steps crowd into the tail.
    assert torch.all(warped[1:-1] > linear[1:-1])
    assert warped.diff()[-1] < linear.diff()[-1]


def test_guidance_changes_the_result():
    dit = FlowMatchingDiT(_tiny_dit_config()).eval()
    c = torch.randn(1, 8, 10)
    plain = dit.sample(c, steps=3, cfg_scale=1.0, generator=torch.Generator().manual_seed(0))
    guided = dit.sample(c, steps=3, cfg_scale=2.0, generator=torch.Generator().manual_seed(0))
    assert not torch.allclose(plain, guided)


def test_context_frames_come_back_exactly():
    """The prefix is pinned, not merely encouraged -- windows must join seamlessly."""
    config = _tiny_dit_config(norm_feat=False)
    dit = FlowMatchingDiT(config).eval()
    c = torch.randn(1, 8, 10)
    context = torch.randn(1, 4, 10)
    out = dit.sample(
        c, steps=3, cfg_scale=1.5, context_latents=context, context_length=4,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(out[:, :, :4], context[:, :, :4], atol=1e-6)
    assert not torch.allclose(out[:, :, 4:], context[:, :, 4:], atol=1e-3)


def test_latent_normalizer_round_trips():
    normalizer = LatentNormalizer(dim=3)
    normalizer.counts.fill_(100)
    normalizer.sum_x.copy_(torch.tensor([100.0, 200.0, -50.0]))
    normalizer.sum_x2.copy_(torch.tensor([200.0, 500.0, 100.0]))
    x = torch.randn(2, 3, 7)
    assert torch.allclose(normalizer.denormalize(normalizer.normalize(x)), x, atol=1e-5)


def test_an_unfitted_normalizer_is_the_identity():
    normalizer = LatentNormalizer(dim=3)
    x = torch.randn(1, 3, 5)
    assert torch.allclose(normalizer.normalize(x), x)


# --- autoencoder decoder ---------------------------------------------------

def test_snake_beta_formula():
    activation = SnakeBeta(2)
    with torch.no_grad():
        activation.alpha.copy_(torch.tensor([0.0, 0.5]))
        activation.beta.copy_(torch.tensor([0.0, -0.5]))
    x = torch.randn(1, 2, 4)
    alpha = activation.alpha.exp().view(1, 2, 1)
    beta = activation.beta.exp().view(1, 2, 1)
    expected = x + (1.0 / (beta + 1e-9)) * torch.sin(x * alpha).pow(2)
    assert torch.allclose(activation(x), expected, atol=1e-6)


def test_decoder_upsamples_by_the_product_of_its_strides():
    decoder = OobleckDecoder(channels=4, latent_dim=3, c_mults=(1, 2), strides=(2, 4)).eval()
    assert decoder.upsample_ratio == 8
    with torch.no_grad():
        audio = decoder(torch.randn(1, 3, 6))
    assert audio.shape == (1, 2, 48)


def test_decoder_config_matches_the_released_geometry():
    decoder = OobleckDecoder()
    assert decoder.upsample_ratio == 1920
    assert decoder.layers[-1].out_channels == 2


def test_decoder_rejects_an_unsupported_config():
    with pytest.raises(ValueError, match="unsupported decoder type"):
        OobleckDecoder.from_config({"model": {"decoder": {"type": "dac"}}})
