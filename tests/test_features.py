import pandas as pd
import pytest

from src.features.build_features import build_features


def hourly_data(periods: int = 30) -> pd.DataFrame:
    times = pd.date_range("2025-01-01", periods=periods, freq="h")
    return pd.DataFrame(
        {
            "time": times,
            "pm2_5": range(periods),
            "temperature_2m": range(periods),
        }
    )


def test_build_features_uses_future_target_and_current_measurements() -> None:
    result = build_features(hourly_data(), target="pm2_5", horizon_hours=24)

    assert len(result) == 6
    assert result.loc[0, "forecast_time"] == pd.Timestamp("2025-01-01 00:00")
    assert result.loc[0, "target_time"] == pd.Timestamp("2025-01-02 00:00")
    assert result.loc[0, "pm2_5_current"] == 0
    assert result.loc[0, "target"] == 24
    assert result.loc[0, "hour"] == 0


@pytest.mark.parametrize("horizon", [0, -1])
def test_build_features_rejects_nonpositive_horizon(horizon: int) -> None:
    with pytest.raises(ValueError, match="horizon_hours"):
        build_features(hourly_data(), target="pm2_5", horizon_hours=horizon)


def test_build_features_rejects_gaps_in_hourly_observations() -> None:
    data = hourly_data().drop(index=5)

    with pytest.raises(ValueError, match="uninterrupted hourly"):
        build_features(data, target="pm2_5", horizon_hours=24)
