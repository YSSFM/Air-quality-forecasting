"""Stage 'train': features -> trained model + metrics.json.

Mirrors notebooks/03_experimentation.ipynb. Chronological split (train / val / test),
all hyperparameters come from params.yaml.
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("models.train")

NON_FEATURE_COLS = ["date", "split", "baseline_persistence"]


def get_model(params: dict):
    cfg = params["train"]
    name, seed = cfg["model"], cfg["random_state"]
    if name == "ridge":
        logger.info("Instantiating: Ridge (alpha=%s)", cfg["ridge"]["alpha"])
        return Ridge(alpha=cfg["ridge"]["alpha"])
    if name == "random_forest":
        rf = cfg["random_forest"]
        logger.info("Instantiating: RandomForestRegressor (n_estimators=%s, max_depth=%s)",
                    rf["n_estimators"], rf["max_depth"])
        return RandomForestRegressor(
            n_estimators=rf["n_estimators"], max_depth=rf["max_depth"],
            min_samples_split=rf["min_samples_split"], random_state=seed, n_jobs=-1,
        )
    if name == "hist_gradient_boosting":
        hgb = cfg["hist_gradient_boosting"]
        logger.info("Instantiating: HistGradientBoostingRegressor (%s)", hgb)
        return HistGradientBoostingRegressor(
            max_iter=hgb["max_iter"], learning_rate=hgb["learning_rate"],
            max_depth=hgb["max_depth"], random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def evaluate(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    with open("params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    target_col = params["features"]["target_col"]
    cfg = params["train"]

    logger.info("Loading features from %s", params["features"]["features_path"])
    df = pd.read_csv(params["features"]["features_path"])
    logger.info("Dataset shape: %s", df.shape)

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS + [target_col]]
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    logger.info("Chronological split: %d train | %d val | %d test rows", len(train), len(val), len(test))

    model = get_model(params)
    logger.info("Training model...")
    model.fit(train[feature_cols], train[target_col])
    logger.info("Training complete.")

    metrics = {}
    for name, part in (("val", val), ("test", test)):
        res = evaluate(part[target_col], model.predict(part[feature_cols]))
        base = evaluate(part[target_col], part["baseline_persistence"])
        metrics.update({f"{name}_{k}": round(v, 4) for k, v in res.items()})
        metrics[f"{name}_baseline_mae"] = round(base["mae"], 4)
        metrics[f"{name}_mae_gain_vs_baseline_pct"] = round(100 * (base["mae"] - res["mae"]) / base["mae"], 2)
        logger.info("%-4s -> MAE: %.2f | RMSE: %.2f | R2: %.4f   (persistence MAE: %.2f)",
                    name.upper(), res["mae"], res["rmse"], res["r2"], base["mae"])

    Path(cfg["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cfg["model_path"])
    logger.info("Saved model artifact -> %s", cfg["model_path"])

    with open(cfg["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics -> %s", cfg["metrics_path"])
    logger.info("Training pipeline complete.")


if __name__ == "__main__":
    main()
