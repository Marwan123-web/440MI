"""Tests for data validation (src.validation)."""
import pandas as pd

from src import validation


def _good_frame(n=3):
    return pd.DataFrame({
        "Age": [10, 40, 70][:n],
        "Gender": ["M", "F", "F"][:n],
        "No-show": ["No", "Yes", "No"][:n],
        "ScheduledDay": ["2016-04-29T18:38:08Z"] * n,
        "AppointmentDay": ["2016-05-10T00:00:00Z"] * n,
        "SMS_received": [0, 1, 0][:n],
        "Scholarship": [0, 0, 1][:n],
    })


def test_valid_frame_passes():
    res = validation.validate(_good_frame())
    assert res.success is True
    assert res.failed_expectations == []


def test_negative_age_fails():
    df = _good_frame()
    df.loc[0, "Age"] = -5
    res = validation.validate(df)
    assert res.success is False
    assert any("between" in f.lower() for f in res.failed_expectations)


def test_bad_label_fails():
    df = _good_frame()
    df.loc[1, "No-show"] = "Maybe"
    res = validation.validate(df)
    assert res.success is False
