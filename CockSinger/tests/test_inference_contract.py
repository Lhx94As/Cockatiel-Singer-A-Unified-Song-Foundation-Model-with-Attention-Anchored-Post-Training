import json

import numpy as np
import pytest

from cocksinger.audio import load_codes
from cocksinger.backends.hf import GenerationConfig
from cocksinger.cli import build_parser
from cocksinger.loader import ContractError, check_weight_files
from cocksinger.prompt import PromptError, build_prompt_ids
from cocksinger.request import SongRequest


@pytest.mark.parametrize("token", [151643, 151644, 151645, 151667, 151668, 151669, True])
def test_control_tokens_and_bools_cannot_be_query_text(token):
    with pytest.raises(PromptError):
        build_prompt_ids([100, token])


def test_exact_prepared_request_is_not_reformatted():
    request = SongRequest.from_dict({"id": "exact", "query_ids": [100, 200], "seed": 0})
    assert request.prompt_ids(None) == build_prompt_ids([100, 200])
    assert SongRequest.from_dict(request.to_dict()).query_ids == [100, 200]


def test_raw_request_is_preserved():
    raw = "An exact request with significant trailing whitespace.\n"
    assert SongRequest.from_dict({"id": "raw", "request": raw}).query == raw


@pytest.mark.parametrize("seed", [True, 1.5, "12"])
def test_non_integer_seeds_rejected(seed):
    with pytest.raises(ValueError):
        SongRequest(id="bad", tags="pop", seed=seed)


def test_metadata_cannot_override_effective_request():
    request = SongRequest(id="safe", tags="folk", metadata={"id": "../unsafe", "tags": "jazz"})
    assert request.to_dict()["id"] == "safe"
    assert request.to_dict()["tags"] == "folk"


def test_missing_second_shard_is_reported_before_loading(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"a": "part1.safetensors", "b": "part2.safetensors"},
    }))
    (tmp_path / "part1.safetensors").write_bytes(b"x" * 1024)
    with pytest.raises(ContractError, match="part2.safetensors"):
        check_weight_files(tmp_path)


def test_truncated_weight_file_is_rejected_before_loading(tmp_path):
    import torch
    from safetensors.torch import save_file

    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(4096)}, str(path))
    with path.open("r+b") as stream:
        stream.truncate(path.stat().st_size - 1024)
    with pytest.raises(ContractError, match="truncated weight shard"):
        check_weight_files(tmp_path)


def test_valid_shard_must_contain_the_indexed_tensors(tmp_path):
    import torch
    from safetensors.torch import save_file

    save_file({"wrong_weight": torch.ones(4096)}, str(tmp_path / "part.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"expected_weight": "part.safetensors"},
    }))
    with pytest.raises(ContractError, match="disagree"):
        check_weight_files(tmp_path)


@pytest.mark.parametrize("array", [np.array([1.5]), np.array([151672]), np.array([[1], [2]]), np.array([])])
def test_decode_rejects_invalid_or_offset_codes(tmp_path, array):
    path = tmp_path / "codes.npy"
    np.save(path, array)
    with pytest.raises(ValueError):
        load_codes(path)


def test_decode_accepts_tokenizer_output(tmp_path):
    path = tmp_path / "codes.npy"
    np.save(path, np.array([[0, 32767]], dtype=np.int64))
    assert load_codes(path) == [0, 32767]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_invalid_temperature(value):
    with pytest.raises(ValueError):
        GenerationConfig(temperature=value)


def test_tokenizer_cli_and_generation_device_defaults():
    args = build_parser().parse_args(["tokenize", "--audio", "in.wav", "--output", "out.npy"])
    assert args.device == "auto"
    assert args.batch_size == 1
    assert args.tokenizer.endswith("CockSinger-models/audio_tokenizer")


def test_v5_token_list_can_load_under_v4_without_changing_ids(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from cocksinger.loader import load_tokenizer

    tokenizer = Tokenizer(WordLevel({"<unk>": 0, "hello": 1, "<music_bos>": 2}, unk_token="<unk>"))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "unk_token": "<unk>", "extra_special_tokens": ["<music_bos>"],
    }))
    monkeypatch.setattr("cocksinger.loader.validate_text_tokenizer", lambda tokenizer: None)
    loaded = load_tokenizer(tmp_path)
    assert loaded.convert_tokens_to_ids("<music_bos>") == 2
    assert 2 in loaded.all_special_ids
