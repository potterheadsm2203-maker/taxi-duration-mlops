import os
import tempfile

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def pytest_configure(config):
    tmp = tempfile.mkdtemp()
    tracking_uri = f"sqlite:///{tmp}/mlflow.db"
    mlflow.set_tracking_uri(tracking_uri)

    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "PULocationID": rng.integers(1, 265, 500),
        "DOLocationID": rng.integers(1, 265, 500),
        "trip_distance": rng.uniform(0.2, 15, 500),
    })
    y = 3 + 3 * X["trip_distance"] + rng.normal(0, 1, 500)
    model = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)

    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(model, name="model")

    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    os.environ["MODEL_URI"] = f"runs:/{run.info.run_id}/model"
