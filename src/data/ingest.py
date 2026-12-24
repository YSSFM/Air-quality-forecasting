"""Download hourly air quality (CAMS via Open-Meteo) and weather (ERA5)
for one city and save a single raw CSV file.

Usage: python -m src.ingest
Data attribution: CAMS ENSEMBLE data provider / Open-Meteo.
"""
from pathlib import Path

import pandas as pd
import requests
import yaml

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"


def load_params(path: str = "D:/MLOPS/Air-quality-forecasting/params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["data"]


def fetch_hourly(url: str, cfg: dict, variables: list, start: str, end: str) -> pd.DataFrame:
    """Call an Open-Meteo endpoint and return an hourly DataFrame."""
    params = {
        "latitude": cfg["latitude"],
        "longitude": cfg["longitude"],
        "hourly": ",".join(variables),
        "start_date": start,
        "end_date": end,
        "timezone": cfg["timezone"],
    }
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    hourly = response.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df


def fetch_by_year(url: str, cfg: dict, variables: list) -> pd.DataFrame:
    """Split the date range into yearly chunks to keep each request small."""
    start = pd.Timestamp(cfg["start_date"])
    end = pd.Timestamp(cfg["end_date"])
    chunks = []
    for year in range(start.year, end.year + 1):
        chunk_start = max(start, pd.Timestamp(f"{year}-01-01"))
        chunk_end = min(end, pd.Timestamp(f"{year}-12-31"))
        print(f"  fetching {chunk_start.date()} -> {chunk_end.date()}")
        chunks.append(
            fetch_hourly(url, cfg, variables,
                         chunk_start.strftime("%Y-%m-%d"),
                         chunk_end.strftime("%Y-%m-%d"))
        )
    return pd.concat(chunks, ignore_index=True)


def main() -> None:
    cfg = load_params()

    print("Air quality:")
    air = fetch_by_year(AIR_URL, cfg, cfg["air_quality_vars"])
    print("Weather:")
    weather = fetch_by_year(WEATHER_URL, cfg, cfg["weather_vars"])

    df = air.merge(weather, on="time", how="inner").sort_values("time")

    # Sanity report: first date with real PM2.5 values
    valid = df.dropna(subset=["pm2_5"])
    print(f"\nRows: {len(df)} | rows with PM2.5: {len(valid)}")
    if valid.empty:
        raise SystemExit("No PM2.5 data returned - check dates/coordinates.")
    print(f"First valid PM2.5: {valid['time'].min()} | last: {valid['time'].max()}")

    out = Path(cfg["raw_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()