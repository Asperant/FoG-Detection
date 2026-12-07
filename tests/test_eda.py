import pandas as pd

from fog_detection.eda import _events, _segments, _timestamp_timebase


def test_segments_split_at_large_timestamp_gaps_and_duplicate_times():
    frame = pd.DataFrame({"timestamp": [0, 16.7, 33.4, 80.0, 80.0, 96.7]})

    segments = _segments(frame, expected_dt=1000 / 60)

    assert [len(segment) for segment in segments] == [3, 1, 2]


def test_timestamp_timebase_uses_data_interval_and_flags_millisecond_claim_conflict():
    unit, expected_dt, scale = _timestamp_timebase(1 / 60)

    assert unit == "seconds_inferred_from_observed_60_hz_interval"
    assert expected_dt == 1 / 60
    assert scale == 1


def test_fog_events_do_not_cross_subject_session_task_or_time_gap_boundaries():
    rows = []
    for subject, timestamps, labels in [
        (1, [0.0, 16.7, 33.4, 50.1], [0, 1, 1, 0]),
        (2, [0.0, 16.7], [1, 1]),
        (1, [1000.0, 1016.7], [1, 0]),
    ]:
        for timestamp, fog in zip(timestamps, labels):
            rows.append({"subjectID": subject, "sessionID": 1, "taskID": 1, "timestamp": timestamp, "fog": fog, "fog_severity": 1 if fog else pd.NA})
    frame = pd.DataFrame(rows)

    events = _events(frame, expected_dt=1000 / 60)

    assert len(events) == 3
    assert [(event["subjectID"], event["samples"]) for event in events] == [(1, 2), (1, 1), (2, 2)]
