import numpy as np
import pytest
import torch

from cocksinger.tokenizer import AudioTokenizer, frame_count, iter_chunks, prepare_waveform
from cocksinger.tokenizer_nn import MusicQuantizer


@pytest.mark.parametrize("samples,expected", [(1, 1), (959, 1), (960, 2), (960000, 1001), (1920000, 2001)])
def test_exact_frame_boundaries(samples, expected):
    assert frame_count(samples) == expected


def test_chunks_repeat_audio_and_keep_boundary_frame():
    audio = torch.arange(960000, dtype=torch.float32).expand(2, -1)
    chunks = list(iter_chunks(audio, 1))
    assert len(chunks) == 2
    assert chunks[0].shape == (1, 2, 960000)
    assert torch.equal(chunks[0], chunks[1])


def test_short_audio_repeats_instead_of_zero_padding():
    audio = torch.tensor([[0.1, -0.2, 0.3], [0.4, -0.5, 0.6]])
    chunk = next(iter_chunks(audio))
    torch.testing.assert_close(chunk[0, :, :9], audio.repeat(1, 3))


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_chunk_batch_sizes(value):
    with pytest.raises(ValueError, match="batch_size"):
        next(iter_chunks(torch.zeros(2, 100), value))


def test_mono_resampling_and_stereo_channel_order():
    pytest.importorskip("torchaudio")
    mono = torch.sin(torch.arange(4800) * 0.1)
    audio = prepare_waveform(mono, 48000)
    assert audio.shape == (2, 2400)
    assert torch.equal(audio[0], audio[1])
    stereo = torch.stack([mono, -mono, mono * 0])
    converted = prepare_waveform(stereo, 24000)
    assert torch.equal(converted[0], mono)
    assert torch.equal(converted[1], -mono)


@pytest.mark.parametrize("audio", [[], [[float("nan")]], torch.zeros(1, 2, 3)])
def test_invalid_audio(audio):
    with pytest.raises(ValueError):
        prepare_waveform(audio, 24000)


def test_quantizer_matches_direct_squared_distance():
    torch.manual_seed(19)
    quantizer = MusicQuantizer().eval()
    features = torch.randn(2, 3, 1024)
    with torch.no_grad():
        projected = quantizer.project(features)
        # Independent oracle: explicit subtraction, rather than dot products.
        distances = (projected[..., None, :] - quantizer.codebook.weight).square().sum(-1)
        expected = distances.argmin(-1)
        actual = quantizer(features, distance_batch_size=2)
    assert torch.equal(actual, expected)


def test_encoder_concatenation_trims_to_real_length():
    # Stub expensive layers, but exercise waveform/chunk/output integration.
    tokenizer = object.__new__(AudioTokenizer)
    tokenizer.encoder = lambda batch: torch.zeros(len(batch), 1000, 1024)
    tokenizer.quantizer = lambda features: torch.arange(1000).expand(len(features), -1)
    result = tokenizer.encode(torch.zeros(2, 960000))
    assert result.shape == (1, 1001)
    assert result.dtype == np.int64
    assert result[0, -2:].tolist() == [999, 0]
