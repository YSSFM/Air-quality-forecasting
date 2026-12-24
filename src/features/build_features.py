"""Stage 'featurize': cleaned hourly data -> daily features + fitted preprocessor.

Mirrors notebooks/02_feature_engineering.ipynb. Target: mean PM2.5 of the NEXT day.
The preprocessor is fitted on the TRAIN period only, then reused unchanged at inference.
"""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("features.build_features")

NON_FEATURE_COLS = ["pm2_5_next_day", "baseline_persistence", "split"]

def aggregate_daily(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly -> daily table (one row per complete calendar day)."""
    df = df_hourly.copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")

    # Wind direction is circular (359 deg is close to 1 deg): use u/v vector components
    rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_u"] = -df["wind_speed_10m"] * np.sin(rad)
    df["wind_v"] = -df["wind_speed_10m"] * np.cos(rad)

    g = df.resample("D")
    daily = pd.DataFrame({
        "pm2_5_mean": g["pm2_5"].mean(),
        "pm2_5_max": g["pm2_5"].max(),
        "pm10_mean": g["pm10"].mean(),
        "dust_mean": g["dust"].mean(),
        "no2_mean": g["nitrogen_dioxide"].mean(),
        "ozone_mean": g["ozone"].mean(),
        "temp_mean": g["temperature_2m"].mean(),
        "humidity_mean": g["relative_humidity_2m"].mean(),
        "pressure_mean": g["pressure_msl"].mean(),
        "wind_speed_mean": g["wind_speed_10m"].mean(),
        "wind_u_mean": g["wind_u"].mean(),
        "wind_v_mean": g["wind_v"].mean(),
        "precip_sum": g["precipitation"].sum(),
    })
    hours_per_day = g["pm2_5"].count()
    daily = daily[hours_per_day == 24]       # drop incomplete days (biased means)
    daily = daily.asfreq("D")                # explicit calendar: shifts below are shifts in DAYS
    daily.index.name = "date"
    return daily


def create_features(daily: pd.DataFrame, lags, rolling_windows) -> pd.DataFrame:
    """Build predictors for day D and the target = mean PM2.5 of day D+1.
    Every predictor only uses information available at the end of day D."""
    out = daily.copy()

    for k in lags:
        out[f"pm2_5_lag{k}"] = out["pm2_5_mean"].shift(k)                 # value k days ago
    for w in rolling_windows:
        out[f"pm2_5_roll{w}"] = out["pm2_5_mean"].rolling(w).mean()       # trailing window ending at D

    doy = out.index.dayofyear
    dow = out.index.dayofweek
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    out["pm2_5_next_day"] = out["pm2_5_mean"].shift(-1)                   # TARGET (day D+1)
    out["baseline_persistence"] = out["pm2_5_mean"]                       # "tomorrow = today" (not a feature)
    return out


def assign_split(index: pd.DatetimeIndex, train_end: str, val_end: str) -> pd.Series:
    """Chronological split on the day D of the features (never random)."""
    split = pd.Series("test", index=index, name="split")
    split[index <= pd.Timestamp(val_end)] = "val"
    split[index <= pd.Timestamp(train_end)] = "train"
    return split


def build_preprocessor(feature_cols) -> ColumnTransformer:
    """Numerical features only (no categorical column in this project)."""
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer(
        transformers=[("num", numerical_pipeline, list(feature_cols))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def main() -> None:
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    feat_cfg, split_cfg = params["features"], params["split"]
    target_col = feat_cfg["target_col"]

    logger.info("Loading cleaned data from %s", params["process"]["cleaned_path"])
    hourly = pd.read_csv(params["process"]["cleaned_path"], parse_dates=["time"])

    daily = aggregate_daily(hourly)
    logger.info("Daily table: %d days (%s -> %s)", len(daily), daily.index.min().date(), daily.index.max().date())

    df = create_features(daily, feat_cfg["lags"], feat_cfg["rolling_windows"])
    n_before = len(df)
    df = df.dropna()
    logger.info("Dropped %d rows without full history or without target", n_before - len(df))

    df["split"] = assign_split(df.index, split_cfg["train_end"], split_cfg["val_end"])
    logger.info("Split sizes: %s", df["split"].value_counts().to_dict())

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    train_mask = df["split"] == "train"

    preprocessor = build_preprocessor(feature_cols)
    preprocessor.fit(df.loc[train_mask, feature_cols])          # fit on TRAIN only
    X_all = preprocessor.transform(df[feature_cols])

    out_df = X_all.copy()
    out_df[target_col] = df[target_col].values
    out_df["baseline_persistence"] = df["baseline_persistence"].values
    out_df["split"] = df["split"].values
    out_df.index = df.index                                     # keep the date
    out_df.index.name = "date"

    Path(feat_cfg["features_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(feat_cfg["preprocessor_path"]).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(feat_cfg["features_path"])
    joblib.dump(preprocessor, feat_cfg["preprocessor_path"])
    logger.info("Saved features (%d columns) -> %s", out_df.shape[1], feat_cfg["features_path"])
    logger.info("Saved preprocessor -> %s", feat_cfg["preprocessor_path"])


if __name__ == "__main__":
    main()
