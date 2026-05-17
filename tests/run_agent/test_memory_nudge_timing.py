"""Tests for time-based periodic memory nudges.

The public memory deep-dive describes the built-in memory review as a
periodic nudge that fires roughly every 300 seconds, not only every N user
turns. Keep the legacy turn-count setting for compatibility, but expose and
honor an explicit seconds cadence.
"""

from __future__ import annotations



def test_default_memory_nudge_seconds_is_300():
    from run_agent import _resolve_memory_nudge_settings

    turn_interval, seconds_interval = _resolve_memory_nudge_settings({})

    assert turn_interval == 10
    assert seconds_interval == 300



def test_memory_nudge_seconds_can_be_disabled_independently():
    from run_agent import _resolve_memory_nudge_settings

    turn_interval, seconds_interval = _resolve_memory_nudge_settings(
        {"nudge_interval": 7, "nudge_interval_seconds": 0}
    )

    assert turn_interval == 7
    assert seconds_interval == 0



def test_time_based_nudge_waits_until_interval_elapsed():
    from run_agent import _should_fire_time_based_memory_nudge

    assert not _should_fire_time_based_memory_nudge(
        now=1_250.0,
        last_review_at=1_000.0,
        interval_seconds=300,
    )

    assert _should_fire_time_based_memory_nudge(
        now=1_301.0,
        last_review_at=1_000.0,
        interval_seconds=300,
    )



def test_time_based_nudge_disabled_when_interval_zero():
    from run_agent import _should_fire_time_based_memory_nudge

    assert not _should_fire_time_based_memory_nudge(
        now=10_000.0,
        last_review_at=0.0,
        interval_seconds=0,
    )
