import numpy as np
import pandas as pd
from src.features import build_features, FEATURES, TARGET


def fake_data(n=24 * 30):
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "consommation": 50000 + rng.normal(0, 1000, n),
        "taux_co2": 30.0,
        "temp": 10 + rng.normal(0, 3, n),
        "wind": 10.0,
    }, index=idx)


def test_all_features_exist():
    out = build_features(fake_data())
    for col in FEATURES:
        assert col in out.columns


def test_no_missing_values_in_features():
    out = build_features(fake_data())
    assert out[FEATURES].isna().sum().sum() == 0


def test_lag_24_is_value_of_yesterday():
    raw = fake_data()
    out = build_features(raw)
    t = out.index[10]
    assert out.loc[t, "lag_24"] == raw.loc[t - pd.Timedelta(hours=24), "consommation"]


def test_no_data_leakage():
    # Aucun lag ne doit etre inferieur a 24 h
    lags = [int(c.split("_")[1]) for c in FEATURES if c.startswith("lag_")]
    assert min(lags) >= 24


def test_calendar_ranges():
    out = build_features(fake_data())
    assert out["hour"].between(0, 23).all()
    assert out["dow"].between(0, 6).all()
    assert set(out["is_weekend"].unique()) <= {0, 1}