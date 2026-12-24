"""Anti-leakage tests for the feature pipeline (run with: python -m pytest)."""
import numpy as np
import pandas as pd

from src.features.build_features import aggregate_daily, assign_split, create_features


def make_hourly(n_days: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=n_days * 24, freq="h")
    n = len(t)
    return pd.DataFrame({
        "time": t,
        "pm2_5": rng.gamma(2, 5, n), "pm10": rng.gamma(2, 9, n), "dust": rng.gamma(2, 3, n),
        "nitrogen_dioxide": rng.gamma(2, 3, n), "ozone": rng.normal(60, 8, n),
        "temperature_2m": rng.normal(18, 5, n), "relative_humidity_2m": rng.uniform(30, 90, n),
        "pressure_msl": rng.normal(1015, 4, n), "wind_speed_10m": rng.gamma(2, 3, n),
        "wind_direction_10m": rng.uniform(0, 360, n), "precipitation": rng.gamma(0.3, 1, n),
    })


def build(hourly):
    return create_features(aggregate_daily(hourly), lags=[1, 2, 3, 7], rolling_windows=[3, 7])


def test_target_is_next_day_mean_and_lag_is_previous_day():
    feats = build(make_hourly())
    d = feats.index[20]
    assert feats.loc[d, "pm2_5_next_day"] == feats.loc[d + pd.Timedelta(days=1), "pm2_5_mean"]
    assert feats.loc[d, "pm2_5_lag1"] == feats.loc[d - pd.Timedelta(days=1), "pm2_5_mean"]


def test_features_of_day_d_do_not_depend_on_the_future():
    hourly = make_hourly()
    full = build(hourly)
    d = full.index[25]
    truncated = build(hourly[hourly["time"] < d + pd.Timedelta(days=1)])    # data stops at end of day D
    feature_cols = [c for c in full.columns if c not in ("pm2_5_next_day",)]
    pd.testing.assert_series_equal(full.loc[d, feature_cols], truncated.loc[d, feature_cols])


def test_split_is_chronological():
    idx = pd.date_range("2024-01-01", periods=100, freq="D")
    split = assign_split(idx, train_end="2024-02-15", val_end="2024-03-15")
    order = {"train": 0, "val": 1, "test": 2}
    assert split.map(order).is_monotonic_increasing
    assert set(split.unique()) == {"train", "val", "test"}
