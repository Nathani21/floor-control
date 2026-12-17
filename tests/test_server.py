import pytest

pytest.importorskip("fastapi", reason="install requirements-dev.txt to test the server")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_index_serves_the_chat_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "floor-control" in response.text


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_strategies():
    assert "bidding" in client.get("/api/strategies").json()["strategies"]


def test_websocket_chat_round_trip():
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "session"

        ws.send_json({"type": "say", "text": "Felix, is inflation hurting the naira?"})
        turn = ws.receive_json()
        assert turn["type"] == "turn"
        assert turn["speakers"] == ["Felix"]

        ws.send_json({"type": "strategy", "name": "no-control"})
        assert ws.receive_json()["strategy"] == "no-control"


def test_websocket_invalid_json_keeps_connection_open():
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "say", "text": "hello"})
        assert ws.receive_json()["type"] == "turn"


def test_each_connection_gets_its_own_session():
    with client.websocket_connect("/ws") as first:
        first.receive_json()
        first.send_json({"type": "say", "text": "python bug"})
        assert first.receive_json()["metrics"]["turns"] == 1

        with client.websocket_connect("/ws") as second:
            second.receive_json()
            second.send_json({"type": "say", "text": "python bug"})
            assert second.receive_json()["metrics"]["turns"] == 1
