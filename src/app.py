import os

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
MODEL_URI = os.getenv(
    "MODEL_URI",
    "mlruns/1/models/m-2f554f37d0fb4769ad0f33566e99d4ef/artifacts"
)
FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]

model = mlflow.sklearn.load_model(MODEL_URI)  # loaded once, at startup

app = FastAPI()


class Trip(BaseModel):
    PULocationID: int
    DOLocationID: int
    trip_distance: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(trip: Trip):
    row = pd.DataFrame(
        [[trip.PULocationID, trip.DOLocationID, trip.trip_distance]],
        columns=FEATURES,
    )
    duration = float(model.predict(row)[0])
    return {"predicted_duration_minutes": round(duration, 2)}
