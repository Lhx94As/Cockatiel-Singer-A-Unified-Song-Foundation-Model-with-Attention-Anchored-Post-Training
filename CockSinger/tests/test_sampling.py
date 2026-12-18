import pytest
import torch

from cocksinger.constants import CODE_END_ID, CODE_START_ID, MUSIC_EOS_ID, VOCAB_SIZE
from cocksinger.sampling import (
    CANDIDATE_COUNT,
    apply_cfg,
    candidate_to_token,
    filter_top_p_top_k,
    gather_candidates,
    sample,
)


def _logits():
    """Full-vocabulary logits whose value encodes the column index."""
    return torch.arange(VOCAB_SIZE, dtype=torch.float32).unsqueeze(0)


def test_candidates_are_eos_then_the_code_range():
    candidates = gather_candidates(_logits())
    assert candidates.shape == (1, CANDIDATE_COUNT)
    assert candidates[0, 0].item() == MUSIC_EOS_ID
    assert candidates[0, 1].item() == CODE_START_ID
    assert candidates[0, -1].item() == CODE_END_ID


def test_candidate_indices_map_back_to_vocabulary_ids():
    assert candidate_to_token(0) == MUSIC_EOS_ID
    assert candidate_to_token(1) == CODE_START_ID
    assert candidate_to_token(CANDIDATE_COUNT - 1) == CODE_END_ID
    mapped = candidate_to_token(torch.tensor([0, 1, CANDIDATE_COUNT - 1]))
    assert mapped.tolist() == [MUSIC_EOS_ID, CODE_START_ID, CODE_END_ID]


def test_too_narrow_logits_are_rejected():
    with pytest.raises(ValueError):
        gather_candidates(torch.zeros(1, 1024))


def test_cfg_scale_one_returns_the_conditional_branch_untouched():
    conditional = torch.randn(2, 8)
    unconditional = torch.randn(2, 8)
    assert apply_cfg(conditional, unconditional, 1.0) is conditional


def test_cfg_blends_away_from_the_unconditional_branch():
    conditional = torch.tensor([[2.0, 0.0]])
    unconditional = torch.tensor([[1.0, 1.0]])
    guided = apply_cfg(conditional, unconditional, 1.5)
    assert torch.allclose(guided, torch.tensor([[2.5, -0.5]]))


def test_cfg_keeps_the_model_dtype():
    conditional = torch.randn(2, 8, dtype=torch.bfloat16)
    unconditional = torch.randn(2, 8, dtype=torch.bfloat16)
    assert apply_cfg(conditional, unconditional, 1.5).dtype is torch.bfloat16


def test_top_k_keeps_exactly_k_entries():
    logits = torch.tensor([[1.0, 5.0, 3.0, 4.0]])
    filtered = filter_top_p_top_k(logits, top_k=2)
    assert torch.isfinite(filtered).sum().item() == 2
    assert filtered[0, 1].item() == 5.0 and filtered[0, 3].item() == 4.0


def test_top_p_keeps_the_smallest_set_that_crosses_the_threshold():
    probabilities = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    filtered = filter_top_p_top_k(probabilities.log(), top_p=0.9)
    assert torch.isfinite(filtered[0]).tolist() == [True, True, True, False]


def test_top_p_of_one_changes_nothing():
    logits = torch.randn(1, 16)
    assert torch.equal(filter_top_p_top_k(logits, top_p=1.0), logits)


def test_greedy_at_zero_temperature():
    logits = torch.tensor([[1.0, 9.0, 3.0]])
    assert sample(logits, temperature=0.0).tolist() == [1]


def test_sampling_is_reproducible_for_a_seed():
    logits = torch.randn(1, 64)
    draws = []
    for _ in range(2):
        generator = torch.Generator()
        generator.manual_seed(1234)
        draws.append(sample(logits, temperature=0.9, generator=generator).tolist())
    assert draws[0] == draws[1]
