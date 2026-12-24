import json
import math
import time

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import load_config, project_path


MODEL_FACTORIES = {
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "xgboost": XGBRegressor,
}


def split_by_target_time(
    data: pd.DataFrame,
    train_end: str,
    validation_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_cutoff = pd.Timestamp(train_end) + pd.Timedelta(days=1)
    validation_cutoff = pd.Timestamp(validation_end) + pd.Timedelta(days=1)
    if train_cutoff >= validation_cutoff:
        raise ValueError("split.train_end must be earlier than split.val_end")

    target_times = pd.to_datetime(data["target_time"])
    train = data.loc[target_times < train_cutoff]
    validation = data.loc[
        (target_times >= train_cutoff) & (target_times < validation_cutoff)
    ]
    test = data.loc[target_times >= validation_cutoff]
    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "The configured train, validation, and test periods must all "
            "contain rows; check split.train_end and split.val_end"
        )
    return train, validation, test


def make_pipeline(model_name: str, random_state: int) -> Pipeline:
    try:
        model_factory = MODEL_FACTORIES[model_name]
    except KeyError as error:
        raise ValueError(f"Unsupported model configured: {model_name}") from error

    model_options = {"random_state": random_state}
    if model_name in {"random_forest", "xgboost"}:
        model_options["n_jobs"] = 1
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", model_factory(**model_options)),
        ]
    )


def regression_metrics(actual: pd.Series, predicted) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def _log_candidate(
    model_name: str,
    best_params: dict,
    cv_rmse: float,
    validation_rmse: float,
    horizon_hours: int,
) -> None:
    with mlflow.start_run(run_name=f"{model_name}-validation"):
        mlflow.log_params(
            {
                "model": model_name,
                "forecast_horizon_hours": horizon_hours,
                **{key: str(value) for key, value in best_params.items()},
            }
        )
        mlflow.log_metrics(
            {"cv_rmse": cv_rmse, "validation_rmse": validation_rmse}
        )


def train(config: dict) -> dict:
    data_path = project_path(config["data"]["processed_path"])
    data = pd.read_csv(data_path, parse_dates=["forecast_time", "target_time"])

    train_data, validation_data, test_data = split_by_target_time(
        data,
        train_end=config["split"]["train_end"],
        validation_end=config["split"]["val_end"],
    )
    feature_columns = [
        column
        for column in data.columns
        if column not in {"forecast_time", "target_time", "target"}
    ]
    if not feature_columns:
        raise ValueError("The processed dataset contains no model features")

    x_train = train_data[feature_columns]
    y_train = train_data["target"]
    search_rows = int(config["training"]["search_rows"])
    if search_rows < 1:
        raise ValueError("training.search_rows must be at least 1")
    search_data = train_data.tail(search_rows)
    x_search = search_data[feature_columns]
    y_search = search_data["target"]
    x_validation = validation_data[feature_columns]
    y_validation = validation_data["target"]
    x_test = test_data[feature_columns]
    y_test = test_data["target"]

    training_config = config["training"]
    random_state = int(training_config["random_state"])
    cross_validator = TimeSeriesSplit(n_splits=int(training_config["cv_splits"]))
    candidates = []

    tracking_path = project_path(config["tracking"]["store_path"])
    artifact_path = project_path(config["tracking"]["artifact_path"])
    tracking_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_path.as_posix()}")
    client = MlflowClient()
    experiment_name = config["tracking"]["experiment_name"]
    if client.get_experiment_by_name(experiment_name) is None:
        client.create_experiment(
            experiment_name,
            artifact_location=artifact_path.as_uri(),
        )
    mlflow.set_experiment(experiment_name)

    for model_name, model_config in config["models"].items():
        if not model_config.get("enabled", False):
            continue
        if model_name not in MODEL_FACTORIES:
            raise ValueError(f"Unsupported model configured: {model_name}")

        search_space = {
            f"regressor__{parameter}": values
            for parameter, values in model_config["search_space"].items()
        }
        if not search_space:
            raise ValueError(f"Model {model_name} has an empty search_space")

        search = RandomizedSearchCV(
            estimator=make_pipeline(model_name, random_state),
            param_distributions=search_space,
            n_iter=int(training_config["n_iter"]),
            scoring=training_config["scoring"],
            cv=cross_validator,
            n_jobs=1,
            random_state=random_state,
            error_score="raise",
            refit=True,
        )
        started = time.perf_counter()
        search.fit(x_search, y_search)
        validation_predictions = search.predict(x_validation)
        validation_rmse = regression_metrics(
            y_validation, validation_predictions
        )["rmse"]
        cv_rmse = float(-search.best_score_)
        best_params = {
            name.removeprefix("regressor__"): value
            for name, value in search.best_params_.items()
        }
        candidate = {
            "model": model_name,
            "cv_rmse": cv_rmse,
            "validation_rmse": validation_rmse,
            "best_params": best_params,
            "fit_seconds": float(time.perf_counter() - started),
        }
        candidates.append(candidate)
        _log_candidate(
            model_name,
            best_params,
            cv_rmse,
            validation_rmse,
            int(config["data"]["forecast_horizon_hours"]),
        )
        print(
            f"{model_name}: CV RMSE={cv_rmse:.3f}, "
            f"validation RMSE={validation_rmse:.3f}"
        )

    if not candidates:
        raise ValueError("Enable at least one model in params.yaml")

    candidates.sort(key=lambda candidate: candidate["validation_rmse"])
    selected = candidates[0]
    final_model = make_pipeline(selected["model"], random_state)
    final_model.set_params(
        **{
            f"regressor__{name}": value
            for name, value in selected["best_params"].items()
        }
    )
    train_validation_data = pd.concat(
        [train_data, validation_data], ignore_index=True
    )
    final_model.fit(
        train_validation_data[feature_columns],
        train_validation_data["target"],
    )
    test_metrics = regression_metrics(y_test, final_model.predict(x_test))

    model_path = project_path(config["outputs"]["model"])
    metrics_path = project_path(config["outputs"]["metrics"])
    comparison_path = project_path(config["outputs"]["comparison"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)

    model_comparison = pd.DataFrame(
        [
            {
                "model": candidate["model"],
                "cv_rmse": candidate["cv_rmse"],
                "validation_rmse": candidate["validation_rmse"],
                "fit_seconds": candidate["fit_seconds"],
                "best_params": json.dumps(candidate["best_params"], sort_keys=True),
            }
            for candidate in candidates
        ]
    )
    model_comparison.to_csv(comparison_path, index=False)

    metrics = {
        "selected_model": selected["model"],
        "forecast_horizon_hours": int(config["data"]["forecast_horizon_hours"]),
        "cv_rmse": selected["cv_rmse"],
        "validation_rmse": selected["validation_rmse"],
        **{f"test_{name}": value for name, value in test_metrics.items()},
        "train_rows": int(len(train_data)),
        "validation_rows": int(len(validation_data)),
        "test_rows": int(len(test_data)),
        "search_rows": int(len(search_data)),
        "feature_count": int(len(feature_columns)),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    joblib.dump(
        {
            "model": final_model,
            "feature_columns": feature_columns,
            "target": config["data"]["target"],
            "forecast_horizon_hours": metrics["forecast_horizon_hours"],
            "selected_model": selected["model"],
        },
        model_path,
    )

    with mlflow.start_run(run_name=f"{selected['model']}-test"):
        mlflow.log_params(
            {
                "model": selected["model"],
                "forecast_horizon_hours": metrics["forecast_horizon_hours"],
                **{
                    key: str(value)
                    for key, value in selected["best_params"].items()
                },
            }
        )
        mlflow.log_metrics(
            {
                "cv_rmse": selected["cv_rmse"],
                "validation_rmse": selected["validation_rmse"],
                **{f"test_{name}": value for name, value in test_metrics.items()},
            }
        )
        mlflow.sklearn.log_model(
            final_model,
            name="model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )
        mlflow.log_artifact(str(comparison_path), artifact_path="reports")

    print(f"Selected {selected['model']}; test metrics: {test_metrics}")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"MLflow tracking store: {tracking_path}")
    return metrics


def main() -> None:
    config = load_config()
    train(config)


if __name__ == "__main__":
    main()
