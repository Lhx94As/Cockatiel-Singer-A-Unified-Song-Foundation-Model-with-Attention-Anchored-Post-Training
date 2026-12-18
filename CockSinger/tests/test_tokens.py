import pytest

from cocksinger.constants import CODE_END_ID, CODE_START_ID, MUSIC_EOS_ID
from cocksinger.tokens import (
    CompletionError,
    check_paired_completions,
    code_to_token,
    completion_to_codes,
    token_to_code,
    validate_codes,
)


def test_code_token_round_trip():
    for code in (0, 1, 17, 32767):
        assert token_to_code(code_to_token(code)) == code
    assert code_to_token(0) == CODE_START_ID
    assert code_to_token(32767) == CODE_END_ID


def test_eos_is_stripped_and_reported():
    codes, ended = completion_to_codes([CODE_START_ID, CODE_START_ID + 5, MUSIC_EOS_ID])
    assert codes == [0, 5]
    assert ended is True


def test_hitting_the_context_limit_is_not_an_eos():
    codes, ended = completion_to_codes([CODE_START_ID + 3])
    assert codes == [3] and ended is False


def test_an_interior_eos_is_an_error():
    with pytest.raises(CompletionError):
        completion_to_codes([CODE_START_ID, MUSIC_EOS_ID, CODE_START_ID])


def test_non_code_tokens_are_rejected():
    with pytest.raises(CompletionError):
        completion_to_codes([151644])
    with pytest.raises(CompletionError):
        validate_codes([0, 32768])


def test_diverged_branches_are_caught():
    check_paired_completions([1, 2, 3], [1, 2, 3])
    with pytest.raises(CompletionError):
        check_paired_completions([1, 2, 3], [1, 2, 4])
