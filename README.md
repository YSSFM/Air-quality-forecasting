# Air Quality Forecasting (MLOps)

Reproducible 24-hour-ahead PM2.5 forecasting for Meknes. The notebook is now
the entry point to a DVC pipeline: feature building, time-ordered model tuning,
validation-based model selection, final test evaluation, and local MLflow
tracking.

## Local setup (Windows)

The project uses the existing DVC local remote at `D:/DVC-Storage`. MLflow
uses SQLite metadata at `D:/DVC-Storage/mlflow/tracking.db` and saves run
artifacts at `D:/DVC-Storage/mlflow/artifacts`; no cloud account or credentials
are required.

```powershell
.\Air\Scripts\Activate.ps1
python -m pip install -r requirements.txt
dvc repro
dvc push
```

`dvc repro` reads the DVC-managed `data/raw/meknes_hourly.csv`, creates the
24-hour forecasting dataset, tunes enabled models, and writes the selected
model to `models/best_model.joblib`. DVC stores the dataset and generated
outputs in its configured local remote. Keep `.dvc/config` local to your
machine; it contains the remote location.

Open the notebook at `notebooks/Air_prediction.ipynb` to run the same pipeline
and inspect the latest metrics and model comparison.

## MLflow

Launch the local UI after running the pipeline:

```powershell
mlflow ui --backend-store-uri sqlite:///D:/DVC-Storage/mlflow/tracking.db --host 127.0.0.1 --port 5000
```

Then open `http://127.0.0.1:5000`. Runs include cross-validation and validation
scores for each candidate and test metrics for the final selected model.

## Forecasting and evaluation

Each row uses measurements available at `forecast_time` to predict PM2.5 at
`target_time` (24 hours later). Calendar features are derived from the target
time. Hyperparameters are selected with expanding-window time-series
cross-validation on the training period, the model is selected on the
validation period, and the test period is held out until final evaluation.
To keep local tuning practical, cross-validation uses the latest 8,000 rows
from the training period; the selected model is then refit on the complete
training and validation periods before its test evaluation.
Change the horizon, date cutoffs, search spaces, and tracking path in
`params.yaml`.

Run focused tests with:

```powershell
pytest
```
