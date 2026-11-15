
from fastapi.testclient import TestClient
from src import api


class FakeModel:
    def predict(self, data):
        assert len(data) == 1
        return [123.45]


def test_predict(monkeypatch):
    monkeypatch.setattr(api, "model", FakeModel())
    client = TestClient(api.app)

    response = client.post(
        "/predict",
        json={
            "latitude": 55.75,
            "longitude": 37.61,
            "accommodates": 2,
            "bathrooms": 1,
            "bedrooms": 1,
            "beds": 1,
            "minimum_nights": 1,
            "neighbourhood_cleansed": "District_A",
            "property_type": "Apartment",
            "room_type": "Entire home/apt"}
    )

    assert response.status_code == 200
    assert response.json() == {"predicted_price": 123.45}


def test_predict_invalid_input():
    client = TestClient(api.app)

    response = client.post(
        "/predict",
        json={
            "latitude": 55.75,
            "longitude": 37.61,
            "accommodates": -2,
            "bathrooms": 1,
            "bedrooms": 1,
            "beds": 1,
            "minimum_nights": 1,
            "neighbourhood_cleansed": "District_A",
            "property_type": "Apartment",
            "room_type": "Entire home/apt"
        }
    )

    assert response.status_code == 422
