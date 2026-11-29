import pytest
from fastapi.testclient import TestClient

from app.main import app

GOOD = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # `with` runs the lifespan (loads the model)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info(client):
    assert "feature_names" in client.get("/model-info").json()


def test_predict_setosa(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == "setosa"
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3


def test_predict_virginica(client):
    r = client.post("/predict", json={"sepal_length": 6.9, "sepal_width": 3.1,
                                      "petal_length": 5.8, "petal_width": 2.2})
    assert r.json()["predicted_class"] == "virginica"


@pytest.mark.parametrize("bad", [
    {**GOOD, "sepal_length": -1},          # negative
    {**GOOD, "petal_width": 0},            # zero not allowed
    {**GOOD, "sepal_width": 99},           # too large
    {**GOOD, "sepal_length": "abc"},       # wrong type
    {"sepal_length": 5.1},                 # missing fields
    {**GOOD, "colour": "red"},             # unexpected field
])
def test_validation_errors_return_422(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/predict-batch", json={"instances": [GOOD, GOOD]})
    assert r.status_code == 200 and r.json()["count"] == 2


def test_empty_batch_rejected(client):
    assert client.post("/predict-batch", json={"instances": []}).status_code == 422
