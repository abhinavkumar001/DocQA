from fastapi.testclient import TestClient

from app.main import app


def test_health_and_empty_document_list():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/documents").json() == []


def test_upload_rejects_unsupported_file_type():
    with TestClient(app) as client:
        response = client.post("/upload", files={"file": ("virus.exe", b"MZ", "application/octet-stream")})
        assert response.status_code == 400
        assert "Unsupported" in response.json()["detail"]


def test_delete_unknown_document_returns_404():
    with TestClient(app) as client:
        assert client.delete("/documents/does-not-exist").status_code == 404


def test_ask_validates_empty_question():
    with TestClient(app) as client:
        assert client.post("/ask", json={"question": ""}).status_code == 422
