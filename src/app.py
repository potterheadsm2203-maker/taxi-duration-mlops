import os

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
MODEL_URI = os.getenv(
    "MODEL_URI", "runs:/e87a7745fdbb4d5ea79a6b76ef3a23ec/model"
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
