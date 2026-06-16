from fastapi.testclient import TestClient
from unittest.mock import patch
from src.api.main import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]

def test_read_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "config" in data

def test_list_files():
    response = client.get("/files")
    assert response.status_code == 200
    data = response.json()
    assert "files" in data

@patch("src.api.main.retrieve")
@patch("src.api.main.generate_answer")
def test_ask_question(mock_generate_answer, mock_retrieve):
    mock_retrieve.return_value = [
        {"score": 0.9, "text": "Mock chunk content", "source": "mock.txt", "chunk_index": 0}
    ]
    mock_generate_answer.return_value = "This is a mock answer."
    
    response = client.post("/ask", json={"question": "What is the mock question?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "This is a mock answer."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source"] == "mock.txt"
    assert data["sources"][0]["score"] == 0.9
