"""Opt-in checks against the released weights.

Skipped unless ``COCKSINGER_CODEC`` points at a codec bundle or checkout::

    COCKSINGER_CODEC=/path/to/codec pytest tests/test_real_weights.py

The expected values were produced by the reference implementation on the same
weights and the same deterministic inputs -- no random draws anywhere, so a
mismatch means either a corrupted download or a real behavioural difference,
not luck. Tolerances are set for float32 reduction-order noise; they are not a
claim of bitwise equality.
"""

import json
import os

import pytest

torch = pytest.importorskip("torch")

CODEC = os.environ.get("COCKSINGER_CODEC")
pytestmark = pytest.mark.skipif(not CODEC, reason="set COCKSINGER_CODEC to run")

# Reference statistics, keyed by stage. `tol` is the per-element tolerance.
EXPECTED = {
    "semantic": {
        "shape": [1, 1024, 400],
        "std": 0.6795638203620911,
        "vmin": -14.373518943786621,
        "vmax": 16.939544677734375,
        "row0": [0.4224025011062622, 0.0779888927936554, 0.23034894466400146,
                 0.009034437127411366, -0.15753740072250366, -0.02925131283700466,
                 0.017762236297130585, 0.09519531577825546],
        "tol": 1e-6,
    },
    "s2a": {
        "shape": [1, 1024, 400],
        "std": 1.7692707777023315,
        "vmin": -6.113249778747559,
        "vmax": 6.338972091674805,
        "row0": [0.3070911169052124, 0.3092878460884094, 0.31157830357551575,
                 0.3135620951652527, 0.3155501186847687, 0.317499577999115,
                 0.319358766078949, 0.321219801902771],
        "tol": 5e-5,
    },
    "dit": {
        "shape": [1, 64, 1000],
        "std": 0.2072780877351761,
        "vmin": -0.955325722694397,
        "vmax": 0.45276594161987305,
        "row0": [-0.07759153842926025, -0.10415240377187729, -0.13831932842731476,
                 -0.1255820393562317, -0.11382976174354553, -0.10753713548183441,
                 -0.10244211554527283, -0.09930773079395294],
        "tol": 5e-5,
    },
    "vae": {
        "shape": [1, 2, 96000],
        "std": 0.10901635140180588,
        "vmin": -0.3364318311214447,
        "vmax": 0.41412219405174255,
        "row0": [0.04520438611507416, 0.055201683193445206, 0.02620476670563221,
                 -0.010653972625732422, -0.04018663614988327, -0.06326626241207123,
                 -0.06853865832090378, -0.07321123033761978],
        "tol": 1e-5,
    },
}

#: Latent-normalization statistics, which decide the scale of every output.
EXPECTED_NORMFEAT = {
    "counts": 100000.0,
    "mean3": [0.006744971498847008, -0.012641427107155323, -0.013147983700037003],
    "std3": [0.9650657176971436, 1.5637731552124023, 0.937846302986145],
}


def _ramp(channels: int, length: int, scale: float = 1.0) -> torch.Tensor:
    """A deterministic stand-in for real activations."""
    channel = torch.arange(channels).float().reshape(1, channels, 1)
    time = torch.arange(length).float().reshape(1, 1, length)
    return scale * torch.sin(0.01 * channel + 0.001 * time)


@pytest.fixture(scope="module")
def codec():
    from cocksinger.codec.decoder import MusicCodecDecoder

    return MusicCodecDecoder.from_pretrained(CODEC, device="cpu", autocast_dtype=None)


def _check(name, actual):
    expected = EXPECTED[name]
    assert list(actual.shape) == expected["shape"]
    assert torch.isfinite(actual).all()
    for key, value in (("std", actual.std()), ("vmin", actual.min()), ("vmax", actual.max())):
        assert value.item() == pytest.approx(expected[key], abs=expected["tol"]), f"{name}.{key}"
    row = actual[0, 0, :8]
    assert torch.allclose(row, torch.tensor(expected["row0"]), atol=expected["tol"]), name


def test_semantic_codebook(codec):
    codes = torch.arange(0, 32768, 41)[:400].long().unsqueeze(0)
    with torch.no_grad():
        _check("semantic", codec.semantic(codes))


def test_semantic_to_acoustic(codec):
    with torch.no_grad():
        _check("s2a", codec.s2a(_ramp(1024, 400)))


def test_diffusion_velocity_field(codec):
    conditioning = _ramp(1024, 1000)
    with torch.no_grad():
        velocity = codec.dit.model(
            torch.zeros(1, 64, 1000),
            conditioning,
            torch.full((1,), 0.3),
            conditioning.mean(dim=2),
        )
    _check("dit", velocity)


def test_autoencoder_decoder(codec):
    channel = torch.arange(64).float().reshape(1, 64, 1)
    time = torch.arange(50).float().reshape(1, 1, 50)
    with torch.no_grad():
        _check("vae", codec.vae(0.5 * torch.sin(0.05 * channel + 0.02 * time)))


def test_latent_normalization_statistics(codec):
    """These set the scale of every decoded latent; zeros would mean they never loaded."""
    normfeat = codec.dit.normfeat
    assert normfeat.counts.item() == pytest.approx(EXPECTED_NORMFEAT["counts"])
    assert normfeat.mean[:3].tolist() == pytest.approx(EXPECTED_NORMFEAT["mean3"], abs=1e-9)
    assert normfeat.std[:3].tolist() == pytest.approx(EXPECTED_NORMFEAT["std3"], abs=1e-6)


def test_output_geometry(codec):
    assert codec.sample_rate == 48000
    assert codec.samples_per_code == 1920


def test_bundle_config_is_the_released_geometry(codec):
    if not (path := os.path.join(CODEC, "config.json")) or not os.path.isfile(path):
        pytest.skip("no config.json (training checkout)")
    config = json.loads(open(path).read())
    assert config["dit"]["depth"] == 32
    assert config["codebook_size"] == 32768
