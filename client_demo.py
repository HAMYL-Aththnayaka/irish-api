"""Call the running API like a real client would. Start the server first."""
import httpx

BASE = "http://127.0.0.1:8000"

good = {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5}
bad = {"sepal_length": -5, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5}

print("GET /health        ->", httpx.get(f"{BASE}/health").json())
r = httpx.post(f"{BASE}/predict", json=good)
print("POST /predict      ->", r.status_code, r.json())
r = httpx.post(f"{BASE}/predict", json=bad)
print("POST /predict (bad)->", r.status_code, r.json()["detail"][0]["msg"])
