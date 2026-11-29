# Serve a Model with FastAPI

A REST API that serves a saved scikit-learn pipeline (Iris classifier).

**Skills covered:** input validation (Pydantic), JSON responses, model loading, testing.

## Project structure
```
iris-api/
├── train.py            # trains + saves the sklearn Pipeline
├── model/              # iris_pipeline.joblib + metadata.json (created by train.py)
├── app/
│   ├── main.py         # FastAPI app and endpoints
│   └── schemas.py      # Pydantic request/response models
├── tests/test_api.py   # pytest suite
├── client_demo.py      # example client
└── requirements.txt
```

## Run it
```bash
pip install -r requirements.txt
python train.py                       # creates the saved pipeline
uvicorn app.main:app --reload         # start the server
```
Open **http://127.0.0.1:8000/docs** for interactive Swagger docs.

## Endpoints
| Method | Path             | Purpose                               |
|--------|------------------|---------------------------------------|
| GET    | `/health`        | Is the server up and model loaded?    |
| GET    | `/model-info`    | Feature names, classes, test accuracy |
| POST   | `/predict`       | Predict one flower                    |
| POST   | `/predict-batch` | Predict up to 100 flowers             |

### Example
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```
Response:
```json
{"predicted_class":"setosa","class_index":0,
 "probabilities":{"setosa":0.97,"versicolor":0.03,"virginica":0.0}}
```

## Input validation
Handled by Pydantic in `app/schemas.py`:
- every field is required and must be a number
- values must be `> 0` and `<= 10` (cm)
- unknown fields are rejected (`extra="forbid"`)
- batch size must be 1–100

Invalid input returns **HTTP 422** with a JSON error describing which field failed.

## Design decisions
1. **Pipeline, not bare model** – scaling is saved inside the pipeline, so the API can't forget to preprocess.
2. **Load once** – the model loads in the `lifespan` handler at startup, not per request.
3. **Response models** – `response_model` guarantees a consistent JSON shape and generates the docs.
4. **Column mapping** – API uses clean names (`sepal_length`); they're mapped to the training column names.

## Tests
```bash
pytest -q
```

## Possible extensions
Dockerfile, API-key auth, request logging, model versioning (`/v2/predict`), deploying to Render/Railway.
"# irish-api" 
