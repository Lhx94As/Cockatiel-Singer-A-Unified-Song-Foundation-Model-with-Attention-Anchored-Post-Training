import pytest
import torch

from cocksinger.codec.windowing import crossfade, plan_windows, tile_codes


@pytest.mark.parametrize(
    "codes,windows,padded",
    [
        (1, 1, 1000),  # far shorter than a window: still one full window
        (249, 1, 1000),
        (250, 1, 1000),
        (1000, 1, 1000),
        (1001, 2, 1750),
        (1750, 2, 1750),
        (16384, 22, 16750),
    ],
)
def test_plan_covers_the_request_with_whole_windows(codes, windows, padded):
    plan = plan_windows(codes)
    assert (plan.window_count, plan.padded_frames) == (windows, padded)
    assert plan.starts[0] == 0
    assert plan.starts[-1] + plan.window_frames == plan.padded_frames
    assert plan.padded_frames >= codes


def test_window_geometry_is_a_three_quarter_hop():
    plan = plan_windows(5000)
    assert (plan.window_frames, plan.hop_frames, plan.overlap_frames) == (1000, 750, 250)


def test_every_window_is_inside_the_padded_sequence():
    plan = plan_windows(4321)
    for start in plan.starts:
        assert start + plan.window_frames <= plan.padded_frames


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        plan_windows(0)


def test_tiling_is_cyclic_and_exact():
    assert tile_codes([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    assert tile_codes([1, 2, 3], 2) == [1, 2]


def test_crossfade_length_and_endpoints():
    previous = torch.ones(2, 100)
    current = torch.zeros(2, 100)
    merged = crossfade(previous, current, 20)
    assert merged.shape == (2, 180)
    assert merged[0, 0].item() == 1.0  # untouched head of the first window
    assert merged[0, -1].item() == 0.0  # untouched tail of the second
    assert 0.0 < merged[0, 90].item() < 1.0  # blended in between


def test_crossfade_total_length_matches_the_plan():
    plan = plan_windows(1001)
    per_frame = 4
    audio = torch.ones(2, plan.window_frames * per_frame)
    for _ in plan.starts[1:]:
        audio = crossfade(audio, torch.ones(2, plan.window_frames * per_frame),
                          plan.overlap_frames * per_frame)
    assert audio.shape[-1] == plan.padded_frames * per_frame
