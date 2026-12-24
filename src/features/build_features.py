import pandas as pd

from src.config import load_config, project_path


def build_features(
    raw_data: pd.DataFrame,
    target: str,
    horizon_hours: int,
) -> pd.DataFrame:
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be at least 1")
    if "time" not in raw_data.columns:
        raise ValueError("Raw data must contain a 'time' column")
    if target not in raw_data.columns:
        raise ValueError(f"Raw data must contain the target column {target!r}")

    data = raw_data.copy()
    data["time"] = pd.to_datetime(data["time"], errors="coerce")
    if data["time"].isna().any():
        raise ValueError("Raw data contains invalid timestamps")

    data = data.sort_values("time").reset_index(drop=True)
    if data["time"].duplicated().any():
        raise ValueError("Raw data contains duplicate timestamps")
    if not data["time"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Raw data must contain uninterrupted hourly observations")

    forecast_time = data["time"]
    target_time = forecast_time + pd.Timedelta(hours=horizon_hours)
    future_target = data[target].shift(-horizon_hours)

    features = data.drop(columns=["time"]).rename(
        columns={target: f"{target}_current"}
    )
    features["hour"] = target_time.dt.hour
    features["day_of_week"] = target_time.dt.day_of_week
    features["month"] = target_time.dt.month

    result = features.copy()
    result.insert(0, "target_time", target_time)
    result.insert(0, "forecast_time", forecast_time)
    result["target"] = future_target
    result = result.dropna(subset=["target"]).reset_index(drop=True)

    if result.empty:
        raise ValueError("No rows remain after applying the forecast horizon")
    return result


def main() -> None:
    config = load_config()
    data_config = config["data"]
    raw_path = project_path(data_config["raw_path"])
    processed_path = project_path(data_config["processed_path"])

    raw_data = pd.read_csv(raw_path)
    processed_data = build_features(
        raw_data,
        target=data_config["target"],
        horizon_hours=int(data_config["forecast_horizon_hours"]),
    )

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    processed_data.to_csv(processed_path, index=False)
    print(
        f"Created {len(processed_data)} forecasting rows at "
        f"{processed_path.relative_to(processed_path.anchor)}"
    )


if __name__ == "__main__":
    main()