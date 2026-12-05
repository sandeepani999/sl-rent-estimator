"""The REST API: endpoints, validation and monitoring counters."""
import pytest
from fastapi.testclient import TestClient

from api.main import app

HOUSE = {"property_type": "House", "district": "Colombo", "location": "Dehiwala",
         "bedrooms": 3, "bathrooms": 2, "size_sqft": 1500, "land_perches": 8}


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "healthy"


def test_version(client):
    body = client.get("/version").json()
    assert body["training_rows"] > 10_000 and set(body["modes"]) == {"structured", "full"}


def test_predict_ok(client):
    r = client.post("/predict", json=HOUSE)
    assert r.status_code == 200
    assert r.json()["rent_feb2023"] > 0


def test_predict_with_description(client):
    r = client.post("/predict", json={**HOUSE, "description": "Luxury house with a swimming pool"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "with ad description" and "Swimming pool" in body["detected_in_description"]


@pytest.mark.parametrize("bad", [
    {"bedrooms": 0},                    # out of range (Pydantic)
    {"property_type": "Castle"},        # not an allowed value (Pydantic)
    {"district": "Atlantis"},           # unknown category (data contract)
    {"rent_lkr": 75000},                # target sent as input -> leakage guard
])
def test_predict_rejects_bad_input(client, bad):
    assert client.post("/predict", json={**HOUSE, **bad}).status_code == 422


def test_batch_accepts_good_rejects_bad(client):
    items = [HOUSE, {**HOUSE, "bedrooms": 50}, {**HOUSE, "property_type": "Apartment",
                                                  "location": "Colombo 3"}]
    body = client.post("/predict/batch", json={"items": items}).json()
    assert body["accepted"] == 2 and body["rejected"] == 1
    assert body["rejections"][0]["index"] == 1


def test_monitoring_counts(client):
    body = client.get("/monitoring/summary").json()
    assert body["predictions"] >= 3 and body["rejected_inputs"] >= 4


def test_api_and_predictor_give_identical_results(client):
    """The app uses RentPredictor directly, the API goes through FastAPI: same answer."""
    from src.predictor import RentPredictor
    p = RentPredictor("models")
    for raw in [HOUSE, {**HOUSE, "description": "Luxury house, A/C, Rs. 90,000 per month"},
                {**HOUSE, "property_type": "Apartment", "location": "Colombo 3", "land_perches": 0}]:
        assert client.post("/predict", json=raw).json() == p.predict_one({"furnishing": "Not stated", **raw})


def test_api_house_without_land_gives_reason(client):
    r = client.post("/predict", json={**HOUSE, "land_perches": 0})
    assert r.status_code == 422 and "a house needs a land size" in r.json()["detail"]


def test_api_rejects_huge_size(client):
    assert client.post("/predict", json={**HOUSE, "size_sqft": 999_999}).status_code == 422
