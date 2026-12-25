from __future__ import annotations

import json

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.main import build_prompt, create_app
from backend.app.schemas import ChatMessage
from backend.app.services.db import ConversationStore
from backend.app.services.runtime import ModelRuntime
from core.model import ModelConfig, TransformerLM
from core.tokenizer import BYTE_ENCODER, SPECIAL_TOKENS, BPETokenizer
from core.training.train import save_checkpoint


def make_base_tokenizer() -> BPETokenizer:
    vocab = list(SPECIAL_TOKENS) + [BYTE_ENCODER[b] for b in range(256)]
    return BPETokenizer(vocab=vocab, merges=[], special_tokens=SPECIAL_TOKENS)


def parse_sse(text: str):
    events = []
    for chunk in text.split("\n\n"):
        for line in chunk.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def make_checkpoint(checkpoints_dir, name: str = "test.pt", max_seq_len: int = 128):
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig(
        vocab_size=260, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_seq_len=max_seq_len
    )
    torch.manual_seed(0)
    model = TransformerLM(cfg)
    save_checkpoint(
        checkpoints_dir / name,
        model=model,
        model_config=cfg,
        tokenizer=make_base_tokenizer(),
        train_config={},
        step=5,
        val_loss=2.0,
        optimizer=None,
    )


@pytest.fixture
def client(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    make_checkpoint(checkpoints)
    runtime = ModelRuntime(project_root=tmp_path, device="cpu", checkpoints_dir=checkpoints)
    store = ConversationStore(tmp_path / "test.db")
    app = create_app(runtime=runtime, store=store, auto_load=False)
    with TestClient(app) as test_client:
        yield test_client, runtime, store, tmp_path


def test_build_prompt():
    messages = [
        ChatMessage(role="system", content="Sei knapp."),
        ChatMessage(role="user", content="Hallo"),
        ChatMessage(role="assistant", content="Hi"),
        ChatMessage(role="user", content="Wie geht es dir?"),
    ]
    assert (
        build_prompt(messages)
        == "System: Sei knapp.\nBenutzer: Hallo\nAssistent: Hi\nBenutzer: Wie geht es dir?\nAssistent:"
    )
    with pytest.raises(ValueError):
        build_prompt([])
    with pytest.raises(ValueError):
        build_prompt([ChatMessage(role="assistant", content="Hi")])


def test_health_and_status(client):
    test_client, _, _, _ = client
    body = test_client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False

    status = test_client.get("/api/model/status").json()
    assert status["loaded"] is False
    assert status["default_checkpoint"] == "checkpoints/test.pt"
    assert status["cuda_available"] in (True, False)


def test_conversation_crud(client):
    test_client, _, _, _ = client
    assert test_client.get("/api/conversations").json() == {"conversations": []}

    created = test_client.post("/api/conversations", json={"title": "Erster Chat"})
    assert created.status_code == 201
    conversation = created.json()
    conversation_id = conversation["id"]
    assert conversation["title"] == "Erster Chat"

    listing = test_client.get("/api/conversations").json()["conversations"]
    assert len(listing) == 1
    assert listing[0]["id"] == conversation_id
    assert listing[0]["message_count"] == 0

    detail = test_client.get(f"/api/conversations/{conversation_id}").json()
    assert detail["messages"] == []

    renamed = test_client.patch(f"/api/conversations/{conversation_id}", json={"title": "Umbenannt"})
    assert renamed.status_code == 200
    assert test_client.get(f"/api/conversations/{conversation_id}").json()["title"] == "Umbenannt"

    assert test_client.get("/api/conversations/999").status_code == 404
    assert test_client.patch("/api/conversations/999", json={"title": "x"}).status_code == 404
    assert test_client.delete("/api/conversations/999").status_code == 404

    deleted = test_client.delete(f"/api/conversations/{conversation_id}")
    assert deleted.status_code == 200
    assert test_client.get("/api/conversations").json() == {"conversations": []}


def test_conversation_store_migrates_workspace_column(tmp_path):
    import sqlite3

    db_path = tmp_path / "old.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER,
                created_at TEXT NOT NULL,
                meta_json TEXT
            );
            INSERT INTO conversations (title, created_at, updated_at)
            VALUES ('Alt', '2026-01-01T00:00:00.000+00:00', '2026-01-01T00:00:00.000+00:00');
            """
        )
    store = ConversationStore(db_path)
    old = store.list_conversations()[0]
    assert old["workspace"] is None
    assert store.set_conversation_workspace(old["id"], "D:/Projekt")
    assert store.get_conversation(old["id"])["workspace"] == "D:/Projekt"
    created = store.create_conversation("Neu", workspace="  D:/Anderes  ")
    assert created["workspace"] == "D:/Anderes"
    assert store.set_conversation_workspace(old["id"], "  ")
    assert store.get_conversation(old["id"])["workspace"] is None


def test_model_load_unload_and_path_safety(client, tmp_path):
    test_client, runtime, _, _ = client
    assert test_client.post("/api/model/load", json={"checkpoint": "../outside.pt"}).status_code == 400
    assert test_client.post("/api/model/load", json={"checkpoint": "missing.pt"}).status_code == 404
    assert test_client.post("/api/model/load", json={"checkpoint": "test.txt"}).status_code == 400
    absolute = str(tmp_path / "checkpoints" / "test.pt")
    assert test_client.post("/api/model/load", json={"checkpoint": absolute}).status_code == 400

    loaded = test_client.post("/api/model/load", json={})
    assert loaded.status_code == 200
    status = loaded.json()
    assert status["loaded"] is True
    assert status["checkpoint"] == "checkpoints/test.pt"
    assert status["step"] == 5
    assert status["params"] > 0
    assert status["device"] == "cpu"
    assert status["vocab_size"] == 260

    assert test_client.get("/api/model/status").json()["loaded"] is True
    assert test_client.get("/api/health").json()["model_loaded"] is True

    unloaded = test_client.post("/api/model/unload")
    assert unloaded.status_code == 200
    assert unloaded.json()["loaded"] is False
    assert runtime.is_loaded is False


def test_chat_requires_loaded_model(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    make_checkpoint(checkpoints)
    runtime = ModelRuntime(project_root=tmp_path, device="cpu", checkpoints_dir=checkpoints)
    app = create_app(
        runtime=runtime,
        store=ConversationStore(tmp_path / "empty.db"),
        auto_load=False,
    )
    with TestClient(app) as test_client:
        response = test_client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Hallo"}], "max_new_tokens": 4},
        )
        assert response.status_code == 200
        events = parse_sse(response.text)
        assert events and events[0]["type"] == "error"
        assert "Kein Modell geladen" in events[0]["message"]


def test_chat_stream_and_persistence(client):
    test_client, _, store, tmp_path = client
    assert test_client.post("/api/model/load", json={}).status_code == 200
    conversation_id = test_client.post("/api/conversations", json={"title": "Chat"}).json()["id"]

    response = test_client.post(
        "/api/chat",
        json={
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": "Hallo"}],
            "max_new_tokens": 6,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    assert events
    done = events[-1]
    assert done["type"] == "done"
    assert done["conversation_id"] == conversation_id
    assert done["finish_reason"] in ("length", "eos")
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert streamed == done["text"]
    assert done["completion_tokens"] <= 6
    assert all(e["type"] in ("token", "done") for e in events)

    conversation = test_client.get(f"/api/conversations/{conversation_id}").json()
    assert [m["role"] for m in conversation["messages"]] == ["user", "assistant"]
    assert conversation["messages"][0]["content"] == "Hallo"
    assert conversation["messages"][1]["content"] == done["text"]
    assert conversation["messages"][1]["meta"]["finish_reason"] == done["finish_reason"]
    assert conversation["messages"][1]["token_count"] == done["completion_tokens"]

    # A follow-up request works and is persisted as additional messages.
    follow_up = test_client.post(
        "/api/chat",
        json={
            "conversation_id": conversation_id,
            "messages": [
                {"role": "user", "content": "Hallo"},
                {"role": "assistant", "content": done["text"]},
                {"role": "user", "content": "Und weiter?"},
            ],
            "max_new_tokens": 4,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
        },
    )
    assert follow_up.status_code == 200
    assert parse_sse(follow_up.text)[-1]["type"] == "done"
    conversation = test_client.get(f"/api/conversations/{conversation_id}").json()
    assert len(conversation["messages"]) == 4


def test_chat_validation_and_errors(client):
    test_client, _, _, _ = client
    assert test_client.post("/api/model/load", json={}).status_code == 200

    bad_role = test_client.post(
        "/api/chat",
        json={"messages": [{"role": "assistant", "content": "Hi"}]},
    )
    assert bad_role.status_code == 400

    assert test_client.post("/api/chat", json={"messages": []}).status_code == 422
    assert (
        test_client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Hi"}], "temperature": -1},
        ).status_code
        == 422
    )
    missing_conversation = test_client.post(
        "/api/chat",
        json={
            "conversation_id": 999,
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert missing_conversation.status_code == 404

    too_long = test_client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "x" * 200}], "max_new_tokens": 4},
    )
    assert too_long.status_code == 200
    events = parse_sse(too_long.text)
    assert events[-1]["type"] == "error"
    assert "zu lang" in events[-1]["message"]


def test_chat_trims_long_history_to_context(client):
    test_client, _, _, _ = client
    assert test_client.post("/api/model/load", json={}).status_code == 200
    conversation_id = test_client.post("/api/conversations", json={"title": "Lang"}).json()["id"]

    long_reply = "Antwort " * 60
    response = test_client.post(
        "/api/chat",
        json={
            "conversation_id": conversation_id,
            "messages": [
                {"role": "user", "content": "Erste Frage"},
                {"role": "assistant", "content": long_reply},
                {"role": "user", "content": "Zweite Frage"},
            ],
            "max_new_tokens": 4,
            "temperature": 0.0,
            "top_k": 0,
            "top_p": 1.0,
        },
    )
    assert response.status_code == 200
    events = parse_sse(response.text)
    done = events[-1]
    assert done["type"] == "done"
    assert done["prompt_tokens"] <= 128 - 4
    assert done["prompt_tokens"] >= 1


def test_index_served(client):
    test_client, _, _, _ = client
    response = test_client.get("/")
    assert response.status_code == 200
    assert "SWIFFERS" in response.text
    assert "text/html" in response.headers["content-type"]
