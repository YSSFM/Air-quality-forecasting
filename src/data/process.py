"""Stage 'process': raw hourly data -> cleaned hourly data (Data Engineer step).

Mirrors notebooks/00_data_engineers.ipynb. It only applies structural fixes:
no outlier removal (PM2.5 spikes are real pollution/dust episodes, see 01_eda.ipynb).
"""
import logging
from pathlib import Path

import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("data.process")

TIME_COL = "time"


def load_params(path: str = "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_schema(df: pd.DataFrame, expected_columns: list) -> pd.DataFrame:
    missing = set(expected_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    df = df.copy()
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    n_before = len(df)
    df_clean = (
        df.drop_duplicates()
        .drop_duplicates(subset=[TIME_COL], keep="first")
        .sort_values(TIME_COL)
        .reset_index(drop=True)
    )
    logger.info("Removed %d duplicate rows. Remaining: %d", n_before - len(df_clean), len(df_clean))
    return df_clean


def ensure_regular_hourly_index(df: pd.DataFrame) -> pd.DataFrame:
    full_range = pd.date_range(df[TIME_COL].min(), df[TIME_COL].max(), freq="h", name=TIME_COL)
    df_out = df.set_index(TIME_COL).reindex(full_range).reset_index()
    logger.info("Added %d missing hourly rows. Total: %d", len(df_out) - len(df), len(df_out))
    return df_out


def handle_missing_values(df: pd.DataFrame, limit_hours: int) -> pd.DataFrame:
    df_clean = df.copy().set_index(TIME_COL)
    numeric_cols = df_clean.select_dtypes(include="number").columns
    missing_cols = df_clean[numeric_cols].isnull().sum()
    missing_cols = missing_cols[missing_cols > 0]

    if missing_cols.empty:
        logger.info("No missing values detected.")
        return df_clean.reset_index()

    for col in missing_cols.index:
        n_missing = int(missing_cols[col])
        df_clean[col] = df_clean[col].interpolate(method="time", limit=limit_hours, limit_direction="both")
        n_left = int(df_clean[col].isnull().sum())
        if n_left > 0:
            median = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median)
            logger.warning("'%s': %d values still missing after interpolation, filled with median=%.2f",
                           col, n_left, median)
        logger.info("'%s': %d missing -> interpolated %d, median-filled %d", col, n_missing, n_missing - n_left, n_left)
    return df_clean.reset_index()


def validate_output(df: pd.DataFrame) -> None:
    assert len(df) > 0, "Cleaned dataframe is empty."
    assert "pm2_5" in df.columns, "Target source column 'pm2_5' missing."
    assert df.isnull().sum().sum() == 0, "Cleaned dataframe still has missing values."
    assert not df.duplicated(subset=[TIME_COL]).any(), "Duplicate timestamps remain."
    assert df[TIME_COL].is_monotonic_increasing, "Time index is not sorted."
    steps = df[TIME_COL].diff().dropna().unique()
    assert len(steps) == 1 and steps[0] == pd.Timedelta(hours=1), f"Irregular time step: {steps}"
    assert (df["pm2_5"] >= 0).all(), "Negative PM2.5 concentrations found."
    assert df["relative_humidity_2m"].between(0, 100).all(), "Humidity outside [0, 100]."
    logger.info("Validation passed. Final shape: %s", df.shape)


def main() -> None:
    params = load_params()
    data_cfg, proc_cfg = params["data"], params["process"]
    expected = [TIME_COL] + data_cfg["air_quality_vars"] + data_cfg["weather_vars"]

    logger.info("Loading raw data from %s", data_cfg["raw_path"])
    df = pd.read_csv(data_cfg["raw_path"])
    logger.info("Raw shape: %s", df.shape)

    df = check_schema(df, expected)
    df = remove_duplicates(df)
    df = ensure_regular_hourly_index(df)
    df = handle_missing_values(df, proc_cfg["interpolation_limit_hours"])
    validate_output(df)

    out = Path(proc_cfg["cleaned_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Saved cleaned data -> %s", out)


if __name__ == "__main__":
    main()
