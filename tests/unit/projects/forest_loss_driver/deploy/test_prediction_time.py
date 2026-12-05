from datetime import UTC, datetime, timedelta

from olmoearth_projects.projects.forest_loss_driver.deploy import (
    get_prediction_time,
    set_prediction_times,
)

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)


def make_feature(event_time: datetime) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [-70, -10]},
        "properties": {
            "oe_start_time": event_time.isoformat(),
            "oe_end_time": event_time.isoformat(),
        },
    }


def test_old_event_gets_eight_weeks() -> None:
    event_time = datetime(2026, 9, 1, tzinfo=UTC)
    assert get_prediction_time(event_time, NOW) == event_time + timedelta(days=56)


def test_recent_event_ends_before_now() -> None:
    event_time = datetime(2026, 11, 20, tzinfo=UTC)
    assert get_prediction_time(event_time, NOW) == NOW - timedelta(days=1)


def test_very_recent_event_is_skipped() -> None:
    assert get_prediction_time(datetime(2026, 12, 4, tzinfo=UTC), NOW) is None
    assert get_prediction_time(datetime(2026, 12, 3, tzinfo=UTC), NOW) is not None


def test_set_prediction_times() -> None:
    old = make_feature(datetime(2026, 9, 1, tzinfo=UTC))
    recent = make_feature(datetime(2026, 12, 4, tzinfo=UTC))
    features = set_prediction_times([old, recent], NOW)
    assert len(features) == 1
    expected = datetime(2026, 10, 27, tzinfo=UTC).isoformat()
    assert features[0]["properties"]["oe_start_time"] == expected
    assert features[0]["properties"]["oe_end_time"] == expected
    # The input features are not modified.
    assert (
        old["properties"]["oe_start_time"]
        == datetime(2026, 9, 1, tzinfo=UTC).isoformat()
    )
