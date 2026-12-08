from fastapi.testclient import TestClient

from api import app
from test_predict import make_test_bundle, write_test_image

client = TestClient(app)


def test_health_reports_ok():
    app.state.model_bundle = None
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": False}


def test_predict_returns_503_when_model_is_missing(tmp_path):
    app.state.model_bundle = None
    image_path = write_test_image(tmp_path)

    with open(image_path, "rb") as image_file:
        response = client.post(
            "/predict", files=[("files", ("sample.jpg", image_file, "image/jpeg"))]
        )

    assert response.status_code == 503


def test_predict_handles_valid_and_broken_files(tmp_path):
    app.state.model_bundle = make_test_bundle()
    image_path = write_test_image(tmp_path)

    with open(image_path, "rb") as image_file:
        response = client.post(
            "/predict",
            files=[
                ("files", ("sample.jpg", image_file, "image/jpeg")),
                ("files", ("broken.jpg", b"not a real image", "image/jpeg")),
            ],
        )

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert body["succeeded"] == 1
    assert body["failed"] == 1
    assert body["results"][0]["filename"] == "sample.jpg"
    assert body["results"][1]["filename"] == "broken.jpg"
    assert body["results"][1]["status"] == "error"
    assert "/" not in body["results"][1]["error"]


def test_index_serves_web_ui():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Surface Inspector" in response.text
