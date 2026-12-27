# NYC Taxi Trip Duration: an MLOps project

![CI](https://github.com/potterheadsm2203-maker/taxi-duration-mlops/actions/workflows/ci.yml/badge.svg)

Predicts how long a NYC yellow taxi trip will take from the pickup zone, dropoff zone, and trip distance, and serves the model through a tested API.

## What it does

- **Training** (`src/train.py`): trains a linear regression and a random forest on January 2025 trips and validates on February 2025.
- **Experiment tracking:** every run's parameters, RMSE, and model are logged with MLflow.
- **Serving** (`src/app.py`): a FastAPI app loads the logged model once at startup and exposes `/health` and `/predict`.
- **Tests and CI:** pytest tests run on every push through GitHub Actions, using a small synthetic model so they don't depend on the real data.

## Results (validated on February 2025)

| Model | RMSE (minutes) |
|---|---|
| Linear regression | 9.62 |
| Random forest (depth 15, 50 trees) | 4.93 |

Random forest depth experiment: depth 10 gave 5.07, depth 15 gave 4.93, depth 20 gave 5.00.

## Run it

~~~
pip install -r requirements.txt
python src/train.py
uvicorn src.app:app --port 8001
~~~

Example request:

~~~
curl -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" -d '{"PULocationID": 161, "DOLocationID": 236, "trip_distance": 2.5}'
~~~

## Roadmap

- Docker image for the API
- Pipeline orchestration and scheduled retraining
- Drift monitoring
## 🐳 Docker Deployment

The FastAPI application is containerized with Docker so it runs in an isolated, reproducible environment.

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) installed and running

### 1. Build the Docker Image

```bash
docker build -t taxi-duration-api .
```

### 2. Run the Container

```bash
docker run -d --name taxi-duration-api -p 8001:8001 taxi-duration-api
```

### 3. Access the API

Once the container is running, open the interactive API docs (Swagger UI) at:

👉 **http://localhost:8001/docs**

### 4. API Endpoints

| Method | Endpoint   | Description                 |
|:------:|------------|-----------------------------|
| GET    | `/health`  | Checks API availability     |
| POST   | `/predict` | Predicts taxi trip duration |

### 5. Example Prediction Request

```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 161, "DOLocationID": 236, "trip_distance": 2.5}'
```

**Example response:**

```json
{
  "predicted_duration_minutes": 15.47
}
```

### 6. Container Management

| Task                    | Command                           |
|-------------------------|-----------------------------------|
| List running containers | `docker ps`                       |
| View logs               | `docker logs taxi-duration-api`   |
| Stop the container      | `docker stop taxi-duration-api`   |
| Remove the container    | `docker rm taxi-duration-api`     |
