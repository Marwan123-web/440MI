"""Tests for feature engineering (src.features)."""
import pandas as pd

from src import features


def _raw_row(**over):
    base = {
        "PatientId": 1.0, "AppointmentID": 1, "Gender": "F",
        "ScheduledDay": "2016-04-29T18:38:08Z",
        "AppointmentDay": "2016-05-10T00:00:00Z",
        "Age": 62, "Neighbourhood": "JARDIM DA PENHA",
        "Scholarship": 0, "Hipertension": 1, "Diabetes": 0,
        "Alcoholism": 0, "Handcap": 0, "SMS_received": 1, "No-show": "No",
    }
    base.update(over)
    return base


def test_waiting_days_computed():
    df = pd.DataFrame([_raw_row()])
    out = features.engineer(df)
    # 2016-04-29 -> 2016-05-10 is 11 days
    assert out["WaitingDays"].iloc[0] == 11


def test_target_encoding_of_label():
    df = pd.DataFrame([_raw_row(**{"No-show": "Yes"}), _raw_row()])
    out = features.engineer(df)
    assert list(out[features.TARGET]) == [1, 0]


def test_any_handicap_is_binary():
    df = pd.DataFrame([_raw_row(Handcap=3)])
    out = features.engineer(df)
    assert out["AnyHandicap"].iloc[0] == 1


def test_clean_drops_impossible_rows():
    rows = [_raw_row(Age=-1), _raw_row(),
            _raw_row(ScheduledDay="2016-05-15T00:00:00Z")]  # negative wait
    df = features.clean(features.engineer(pd.DataFrame(rows)))
    assert len(df) == 1
    assert (df["Age"] >= 0).all() and (df["WaitingDays"] >= 0).all()


def test_neighbourhood_rate_roundtrip():
    df = features.engineer(pd.DataFrame([
        _raw_row(Neighbourhood="A", **{"No-show": "Yes"}),
        _raw_row(Neighbourhood="A", **{"No-show": "No"}),
        _raw_row(Neighbourhood="B", **{"No-show": "No"}),
    ]))
    rate_map, global_rate = features.fit_neighbourhood_rate(df)
    assert rate_map["A"] == 0.5
    applied = features.apply_neighbourhood_rate(
        pd.DataFrame([{"Neighbourhood": "UNSEEN"}]), rate_map, global_rate)
    assert applied["NeighbourhoodRate"].iloc[0] == global_rate
