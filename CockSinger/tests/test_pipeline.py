"""The pipeline's file layout, with both stages stubbed out."""

import json

import pytest

torch = pytest.importorskip("torch")

from cocksinger.backends.hf import Generation  # noqa: E402
from cocksinger.codec.base import CodecDecoder  # noqa: E402
from cocksinger.constants import SAMPLES_PER_CODE  # noqa: E402
from cocksinger.pipeline import SongPipeline  # noqa: E402
from cocksinger.request import SongRequest  # noqa: E402


class StubGenerator:
    def generate(self, requests, config, **kwargs):
        return [
            Generation(
                id=r.id, codes=[1, 2, 3, 4], ended_on_eos=True, prompt_tokens=10, seed=7
            )
            for r in requests
        ]


class StubCodec(CodecDecoder):
    def decode(self, codes):
        return torch.zeros(2, len(codes) * SAMPLES_PER_CODE)


def test_run_writes_audio_codes_and_metadata(tmp_path):
    pipeline = SongPipeline(StubGenerator(), StubCodec())
    results = pipeline.run([SongRequest(id="demo", tags="pop", lyrics="la")], tmp_path)

    assert (tmp_path / "audio/demo.wav").is_file()
    assert (tmp_path / "codes/demo.npy").is_file()
    metadata = json.loads((tmp_path / "metadata/demo.json").read_text())
    assert metadata["id"] == "demo"
    assert metadata["ended_on_eos"] is True
    assert metadata["metadata"]["code_count"] == 4
    # Codes live in their own file; the sidecar stays small.
    assert "codes" not in metadata
    assert results[0].duration_seconds == pytest.approx(4 / 25)


def test_codes_are_written_even_without_a_codec(tmp_path):
    pipeline = SongPipeline(StubGenerator(), codec=None)
    results = pipeline.run([SongRequest(id="demo", tags="pop")], tmp_path)
    assert (tmp_path / "codes/demo.npy").is_file()
    assert not (tmp_path / "audio").exists()
    assert results[0].audio_path is None


def test_decoding_without_a_codec_is_a_clear_error(tmp_path):
    pipeline = SongPipeline(StubGenerator(), codec=None)
    generation = StubGenerator().generate([SongRequest(id="a", tags="pop")], None)[0]
    with pytest.raises(RuntimeError, match="no codec"):
        pipeline.decode(generation)


def test_existing_output_is_rejected_before_generation(tmp_path):
    pipeline = SongPipeline(StubGenerator())
    request = SongRequest(id="demo", tags="pop")
    pipeline.run([request], tmp_path)
    with pytest.raises(FileExistsError):
        pipeline.run([request], tmp_path)


def test_codes_and_metadata_survive_decoder_failure(tmp_path):
    class BrokenCodec(StubCodec):
        def decode(self, codes):
            raise RuntimeError("decoder unavailable")

    pipeline = SongPipeline(StubGenerator(), BrokenCodec())
    with pytest.raises(RuntimeError, match="decoder unavailable"):
        pipeline.run([SongRequest(id="demo", tags="pop")], tmp_path)
    assert (tmp_path / "codes/demo.npy").exists()
    assert (tmp_path / "inputs/demo.json").exists()
    assert json.loads((tmp_path / "metadata/demo.json").read_text())["ended_on_eos"] is True


def test_sequential_decode_releases_model_before_loading_codec(tmp_path, monkeypatch):
    events = []

    class Generator(StubGenerator):
        def close(self):
            events.append("closed")

    def load_codec(*args, **kwargs):
        assert events == ["closed"]
        assert (tmp_path / "codes/demo.npy").exists()
        events.append("codec")
        return StubCodec()

    monkeypatch.setattr("cocksinger.codec.decoder.MusicCodecDecoder.from_pretrained", load_codec)
    pipeline = SongPipeline(Generator())
    pipeline._deferred_codec = ("unused", "cpu", {})
    pipeline.run([SongRequest(id="demo", tags="pop")], tmp_path)
    assert events == ["closed", "codec"]
