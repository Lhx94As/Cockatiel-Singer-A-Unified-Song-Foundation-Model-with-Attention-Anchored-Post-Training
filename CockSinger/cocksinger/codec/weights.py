"""Getting codec weights out of checkpoints and into these modules.

Two sources are supported.  A **released bundle** is a single safetensors file
with prefixed keys plus a small config, and loads directly.  **Training
checkpoints** are the originals: a 21 GB file whose optimizer state, EMA copy
and four frozen submodels dwarf the roughly 1.3 B parameters inference actually
needs.  ``scripts/convert_codec_checkpoint.py`` turns the latter into the
former; this module is the extraction logic they share.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

StateDict = dict[str, torch.Tensor]


class CheckpointError(RuntimeError):
    """Raised when a checkpoint does not contain what this codec needs."""


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Mapping[str, Any]:
    """Read a ``.pt``/``.ckpt`` or ``.safetensors`` file."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device=map_location)
    # Training checkpoints hold optimizer state and other non-tensor objects, so
    # they cannot be read with weights_only.
    return torch.load(str(path), map_location=map_location, weights_only=False)


def _inner_state_dict(checkpoint: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
    if not isinstance(state, Mapping):
        raise CheckpointError("checkpoint does not contain a state dict")
    return state


def strip_prefixes(key: str, *prefixes: str) -> str:
    for prefix in prefixes:
        key = key.replace(prefix, "")
    return key


def fold_weight_norm(state: Mapping[str, torch.Tensor]) -> StateDict:
    """Collapse ``weight_g``/``weight_v`` pairs into a plain ``weight``.

    The autoencoder was trained with weight normalization, which stores a
    direction and a magnitude separately.  At inference the two never change, so
    folding them removes a deprecated parametrization, a per-forward
    normalization, and any disagreement between torch versions about how the
    reparametrized tensors should be named.
    """
    folded: StateDict = {}
    for key, value in state.items():
        if key.endswith(".weight_v"):
            base = key[: -len("_v")]
            magnitude = state.get(base + "_g")
            if magnitude is None:
                raise CheckpointError(f"{key} has no matching weight_g")
            dims = tuple(range(1, value.dim()))
            folded[base] = magnitude * value / value.norm(dim=dims, keepdim=True)
        elif key.endswith(".weight_g"):
            continue
        else:
            folded[key] = value
    return folded


def extract_dit(checkpoint: Mapping[str, Any]) -> StateDict:
    """Pull the diffusion transformer out of a training checkpoint.

    The EMA copy is used when present -- it is what the reference evaluation
    decoded with -- but the latent normalization statistics are taken from the
    live state dict, since they are accumulated counters rather than something
    an exponential moving average is meaningful for.
    """
    state = _inner_state_dict(checkpoint)
    statistics = {
        strip_prefixes(key, "module.", "dit."): value
        for key, value in state.items()
        if "normfeat" in key
    }
    ema = checkpoint.get("ema") if isinstance(checkpoint, Mapping) else None
    if ema:
        weights = dict(ema)
    else:
        weights = {
            strip_prefixes(key, "module.")[len("dit.") :]: value
            for key, value in state.items()
            if strip_prefixes(key, "module.").startswith("dit.")
        }
    if not weights:
        raise CheckpointError("no diffusion transformer weights found")
    weights.update(statistics)
    return weights


def extract_s2a(checkpoint: Mapping[str, Any]) -> StateDict:
    """Pull the semantic-to-acoustic decoder, which lives in the same file."""
    state = _inner_state_dict(checkpoint)
    weights = {
        strip_prefixes(key, "module.", "s2a_decoder."): value
        for key, value in state.items()
        if "s2a_decoder" in key
    }
    if not weights:
        raise CheckpointError("no semantic-to-acoustic decoder weights found")
    return weights


def extract_semantic(checkpoint: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pull the codebook and its output projection.

    These two tensors are all that a 5 GB tokenizer checkpoint contributes to
    decoding; everything else in it belongs to the audio encoder that produced
    the codes in the first place.
    """
    state = _inner_state_dict(checkpoint)
    candidates = [
        ("model.vq.embedding.weight", "model.vq_proj_out.weight"),
        ("vq.embedding.weight", "vq_proj_out.weight"),
        ("embedding", "proj_out.weight"),
    ]
    for embedding_key, projection_key in candidates:
        if embedding_key in state and projection_key in state:
            return state[embedding_key], state[projection_key]
    raise CheckpointError(
        "no semantic codebook found; expected model.vq.embedding.weight and "
        "model.vq_proj_out.weight"
    )


def extract_vae_decoder(checkpoint: Mapping[str, Any]) -> StateDict:
    """Pull the autoencoder's decoder half and fold its weight normalization."""
    state = _inner_state_dict(checkpoint)
    decoder = {
        key[len("decoder.") :]: value
        for key, value in state.items()
        if key.startswith("decoder.")
    }
    if not decoder:
        raise CheckpointError("no autoencoder decoder weights found")
    return fold_weight_norm(decoder)


def load_into(module: torch.nn.Module, weights: Mapping[str, torch.Tensor], *, label: str) -> None:
    """Load weights and fail loudly on anything the module actually needs.

    ``strict=True`` is too strict -- training checkpoints carry extra heads that
    inference has no use for -- but silently accepting missing weights would
    leave a randomly initialized block in the middle of the model, which decodes
    to plausible-sounding noise rather than to an error.
    """
    incompatible = module.load_state_dict(weights, strict=False)
    missing = [key for key in incompatible.missing_keys]
    if missing:
        raise CheckpointError(
            f"{label}: checkpoint is missing {len(missing)} parameters, "
            f"starting with {missing[:4]}"
        )


def select_inference_tensors(tensors: Mapping[str, torch.Tensor], config) -> StateDict:
    """Keep exactly the prefixed tensors the codec's modules need.

    Training checkpoints carry heads inference never builds -- the
    representation-alignment projection, for one -- and a bundle is worth more
    when it holds only what gets used.  Checking coverage here also means a
    missing parameter surfaces while packing, rather than after someone spends
    an hour downloading the result.
    """
    from .dit import FlowMatchingDiT
    from .s2a import S2ADecoder
    from .vae import OobleckDecoder

    with torch.device("meta"):
        expected = {
            "dit.": set(FlowMatchingDiT(config.dit).state_dict()),
            "s2a.": set(S2ADecoder(config.s2a).state_dict()),
            "vae.": set(
                OobleckDecoder.from_config(config.vae).state_dict()
                if config.vae
                else OobleckDecoder().state_dict()
            ),
            "semantic.": {"embedding", "proj_out.weight"},
        }
    kept: StateDict = {}
    for prefix, names in expected.items():
        present = {key[len(prefix) :] for key in tensors if key.startswith(prefix)}
        missing = sorted(names - present)
        if missing:
            raise CheckpointError(
                f"{prefix.rstrip('.')}: missing {len(missing)} parameters, "
                f"starting with {missing[:4]}"
            )
        kept.update({prefix + name: tensors[prefix + name] for name in names})
    return kept
