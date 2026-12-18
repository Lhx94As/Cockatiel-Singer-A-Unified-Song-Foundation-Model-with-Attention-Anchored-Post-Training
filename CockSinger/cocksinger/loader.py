"""Checkpoint loading with an explicit contract check.

The generation code assumes a specific vocabulary layout.  Rather than let a
mismatched checkpoint produce quiet nonsense -- codes shifted by a few IDs still
decode to *something* -- the contract is verified against ``config.json`` before
any weight is read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constants import (
    ARCHITECTURE,
    CODE_END_ID,
    CODE_START_ID,
    MUSIC_BOS_ID,
    MUSIC_EOS_ID,
    MUSIC_VOCAB_START_ID,
    VOCAB_SIZE,
)


class ContractError(RuntimeError):
    """Raised when a checkpoint is not the architecture this package decodes."""


def read_config(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path) / "config.json"
    if not path.is_file():
        raise ContractError(f"no config.json under {model_path}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_contract(config: dict[str, Any]) -> dict[str, Any]:
    """Verify the vocabulary layout this package hard-codes."""
    expected = {
        "architectures": [ARCHITECTURE],
        "vocab_size": VOCAB_SIZE,
        "music_vocab_start_id": MUSIC_VOCAB_START_ID,
        "music_bos_token_id": MUSIC_BOS_ID,
        "music_eos_token_id": MUSIC_EOS_ID,
        "music_code_start_id": CODE_START_ID,
        "music_code_end_id": CODE_END_ID,
        "music_input_output_split": True,
        "tie_word_embeddings": True,
    }
    wrong = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if wrong:
        details = ", ".join(f"{k}={a!r} (expected {b!r})" for k, (a, b) in wrong.items())
        raise ContractError(f"checkpoint does not match the CockSinger contract: {details}")
    return config


def _normalize_rope(config) -> None:
    """Bridge the v5 ``rope_parameters`` block to older ``rope_theta`` configs.

    A checkpoint written by a newer transformers stores RoPE settings in a
    nested block.  An older ``Qwen3Config`` ignores it and silently falls back to
    its own default theta, which detunes every position.  Copy it forward.
    """
    parameters = getattr(config, "rope_parameters", None)
    if not isinstance(parameters, dict):
        return
    theta = parameters.get("rope_theta")
    if theta is not None and float(getattr(config, "rope_theta", 0) or 0) != float(theta):
        config.rope_theta = float(theta)
    scaling = parameters.get("rope_scaling")
    if scaling is not None and getattr(config, "rope_scaling", None) is None:
        config.rope_scaling = scaling


def resolve_dtype(dtype: str | Any, device: str):
    import torch

    if not isinstance(dtype, str):
        return dtype
    if dtype == "auto":
        return torch.float32 if str(device).startswith(("cpu", "mps")) else torch.bfloat16
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]


def _from_pretrained(cls, model_path, torch_dtype, **kwargs):
    """``from_pretrained`` across the ``torch_dtype`` -> ``dtype`` rename."""
    try:
        return cls.from_pretrained(str(model_path), dtype=torch_dtype, **kwargs)
    except TypeError:
        return cls.from_pretrained(str(model_path), torch_dtype=torch_dtype, **kwargs)


def load_model(
    model_path: str | Path,
    *,
    device: str = "cuda",
    dtype: str = "auto",
    attn_implementation: str | None = "sdpa",
    trust_remote_code: bool = False,
):
    """Load the frozen checkpoint onto ``device`` in eval mode.

    With ``trust_remote_code=False`` (the default) the architecture class in this
    package is used; the checkpoint's own ``modeling_*.py`` is equivalent, so
    either path yields the same weights and the same outputs.
    """
    from transformers import AutoModelForCausalLM

    from .runtime import resolve_device

    device = str(resolve_device(device))
    model_path = Path(model_path).expanduser().resolve()
    check_contract(read_config(model_path))
    check_weight_files(model_path)
    torch_dtype = resolve_dtype(dtype, device)

    if trust_remote_code:
        model = _from_pretrained(
            AutoModelForCausalLM,
            model_path,
            torch_dtype,
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation=attn_implementation,
        )
    else:
        from .modeling import Qwen3MusicSplitConfig, Qwen3MusicSplitForCausalLM

        config = Qwen3MusicSplitConfig.from_pretrained(str(model_path), local_files_only=True)
        _normalize_rope(config)
        config.use_cache = True
        model = _from_pretrained(
            Qwen3MusicSplitForCausalLM,
            model_path,
            torch_dtype,
            config=config,
            local_files_only=True,
            attn_implementation=attn_implementation,
        )
    model.config.use_cache = True
    return model.to(device).eval()


def load_tokenizer(model_path: str | Path):
    from transformers import AutoTokenizer, __version__

    model_path = Path(model_path).expanduser().resolve()
    if not (model_path / "tokenizer.json").is_file():
        raise ContractError(f"Missing text tokenizer: {model_path / 'tokenizer.json'}")
    options = {}
    metadata_path = model_path / "tokenizer_config.json"
    if metadata_path.is_file() and int(__version__.split(".")[0]) < 5:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        extra = metadata.get("extra_special_tokens")
        if isinstance(extra, list):
            # Transformers 5 stores a token list here. In 4.x this field means
            # a mapping of named multimodal tokens; pass the list through its
            # supported additional-special-token argument instead.
            options = {"extra_special_tokens": {}, "additional_special_tokens": extra}
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, **options)
    validate_text_tokenizer(tokenizer)
    return tokenizer


def validate_text_tokenizer(tokenizer) -> None:
    from .prompt import UNCONDITIONAL_QUERY, UNCONDITIONAL_QUERY_IDS, encode_query

    for name, expected in {
        "<music_bos>": MUSIC_BOS_ID, "<music_eos>": MUSIC_EOS_ID,
        "<music_00000>": CODE_START_ID, "<music_32767>": CODE_END_ID,
        "<|im_start|>": 151644, "<|im_end|>": 151645,
        "<think>": 151667, "</think>": 151668,
    }.items():
        if tokenizer.convert_tokens_to_ids(name) != expected:
            raise ContractError(f"Text tokenizer mismatch: {name} must have ID {expected}")
    if encode_query(tokenizer, UNCONDITIONAL_QUERY) != UNCONDITIONAL_QUERY_IDS:
        raise ContractError("Text tokenizer does not match the unconditional music prompt")


def check_weight_files(model_path: str | Path) -> None:
    from safetensors import safe_open

    root = Path(model_path).resolve()
    index = root / "model.safetensors.index.json"
    names = {"model.safetensors"}
    mapping = None
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        names = set(mapping.values())
    missing = []
    for name in sorted(names):
        path = root / name
        if path.resolve().parent != root:
            raise ContractError(f"Invalid checkpoint shard path: {name}")
        if not path.is_file() or path.stat().st_size < 1024:
            missing.append(name)
    if missing:
        raise ContractError("Missing model weights (or LFS pointers): " + ", ".join(missing))
    for name in sorted(names):
        try:
            # Validates data offsets against the actual file length without
            # materializing tensors, including partially downloaded shards.
            with safe_open(root / name, framework="pt", device="cpu") as weights:
                keys = set(weights.keys())
        except Exception as error:
            raise ContractError(f"Invalid or truncated weight shard {name}: {error}") from error
        if mapping is not None:
            expected = {key for key, filename in mapping.items() if filename == name}
            if keys != expected:
                raise ContractError(f"Tensor names in {name} disagree with the checkpoint index")


def load(
    model_path: str | Path, **kwargs
) -> tuple[Any, Any]:
    """Load model and tokenizer together."""
    tokenizer = load_tokenizer(model_path)
    return load_model(model_path, **kwargs), tokenizer
