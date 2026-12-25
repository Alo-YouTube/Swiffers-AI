"""Tests for the llama.cpp engine helpers, approvals and llama-mode API."""

from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app, save_uploaded_images
from backend.app.schemas import ChatMessage, ChatRequest
from backend.app.services.approvals import ApprovalRegistry
from backend.app.services.db import ConversationStore
from backend.app.services.llm_engine import LlamaEngine, parse_tool_call, requests_tool_action
from backend.app.services.workspace import Workspace


# --------------------------------------------------------------- parse_tool_call
@pytest.mark.parametrize(
    "raw",
    [
        '{"name": "list_files", "arguments": {"path": "."}}',
        '{"name": "list_files"}',
        '<tool_call>{"name": "run_command", "arguments": {"command": "python --version"}}</tool_call>',
        '{"name": "run_command", "arguments": {"command": "  echo hi  "}}',
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>',
        'Klar.\n<tool_call>\n{"name": "write_file", "arguments": {"path": "a.txt", "content": "x"}}\n</tool_call>',
        '```json\n{"name": "delete_file", "arguments": {"path": "a.txt"}}\n```',
    ],
)
def test_parse_tool_call_variants(raw: str) -> None:
    parsed = parse_tool_call(raw)
    assert parsed is not None
    assert parsed["name"] in {"list_files", "read_file", "write_file", "delete_file", "run_command"}
    assert isinstance(parsed["arguments"], dict)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "Nur eine normale Antwort.",
        "<tool_call>kein json</tool_call>",
        '{"arguments": {}}',
        '[1, 2, 3]',
        '{"name": "list_files", "arguments": "nicht objekt"}',
    ],
)
def test_parse_tool_call_rejects_invalid(raw: str) -> None:
    assert parse_tool_call(raw) is None


# ----------------------------------------------------------------- approvals
def test_approval_registry_roundtrip() -> None:
    registry = ApprovalRegistry()
    approval_id = registry.create("write_file", {"path": "a.txt"})
    assert registry.pending_count() == 1
    assert registry.resolve(approval_id, True) is True
    assert registry.wait(approval_id, timeout=1.0) is True
    assert registry.pending_count() == 0
    assert registry.resolve(approval_id, True) is False


def test_approval_registry_wait_and_timeout() -> None:
    registry = ApprovalRegistry()
    approval_id = registry.create("delete_file", {"path": "a.txt"})
    outcome: List[Any] = []

    def waiter() -> None:
        outcome.append(registry.wait(approval_id, timeout=2.0))

    thread = threading.Thread(target=waiter)
    thread.start()
    assert registry.resolve(approval_id, False) is True
    thread.join(timeout=3.0)
    assert outcome == [False]

    expired = registry.create("write_file", {"path": "b.txt"})
    assert registry.wait(expired, timeout=0.05) is None
    assert registry.pending_count() == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Erstelle ein Snake-Spiel als HTML-Datei.", True),
        ("Baue eine kleine Website ueber Katzen.", True),
        ("Schreibe eine Python-Datei hallo.py", True),
        ("Leg den Ordner src an", True),
        ("Lies notiz.txt", True),
        ("Bearbeite die Datei notiz.txt", True),
        ("Fuege in notiz.txt eine Zeile hinzu", True),
        ("Aendere Milch in Hafermilch", True),
        ("Fuehre python --version aus", True),
        ("create a file called notes.txt", True),
        ("Was ist die Hauptstadt von Frankreich?", False),
        ("Was kannst du?", False),
        ("Wie erstelle ich eine Datei in Python?", False),
        ("Erklaere mir, was eine Datei ist.", False),
        ("Beschreibe das Bild.", False),
    ],
)
def test_requests_tool_action_detection(text: str, expected: bool) -> None:
    assert requests_tool_action(text) is expected


def _fake_native_stream(name: str, arguments: str):
    def stream(payload: Dict[str, Any]):
        for index, start in enumerate(range(0, len(arguments), 9)):
            fragment = arguments[start : start + 9]
            function: Dict[str, Any] = {"arguments": fragment}
            if index == 0:
                function["name"] = name
            yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": function}]}}]}
        yield {
            "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 90, "completion_tokens": len(arguments)},
        }
    return stream


# ------------------------------------------------------------- engine helpers
def _engine_without_model(tmp_path: Path) -> LlamaEngine:
    config = {
        "engine": "llama.cpp",
        "llama_server": "missing.exe",
        "model": "missing.gguf",
        "host": "127.0.0.1",
        "port": 8099,
        "context_size": 4096,
        "workspace": "ws",
        "uploads": "uploads",
        "log": "llama.log",
    }
    root = tmp_path / "proj"
    root.mkdir()
    return LlamaEngine(root, config=config)


def test_prepare_messages_injects_system_and_images(tmp_path: Path) -> None:
    engine = _engine_without_model(tmp_path)
    messages = [
        ChatMessage(role="system", content="Zusatzregel."),
        ChatMessage(role="user", content="Was ist das?"),
    ]
    prepared = engine._prepare_messages(messages, ["data:image/png;base64,AAAA"])
    assert prepared[0]["role"] == "system"
    assert "Zusatzregel." in prepared[0]["content"]
    assert "write_file" in prepared[0]["content"]
    user = prepared[-1]
    assert isinstance(user["content"], list)
    assert user["content"][0] == {"type": "text", "text": "Was ist das?"}
    assert user["content"][1]["type"] == "image_url"
    assert user["content"][1]["image_url"]["url"].startswith("data:image/png")


def test_prepare_messages_drops_old_history_beyond_limit(tmp_path: Path) -> None:
    engine = _engine_without_model(tmp_path)
    messages = []
    for i in range(6):
        messages.append(ChatMessage(role="user", content=f"frage {i} " + "x" * 2500))
        messages.append(ChatMessage(role="assistant", content=f"antwort {i} " + "y" * 2500))
    messages.append(ChatMessage(role="user", content="letzte frage"))
    prepared = engine._prepare_messages(messages, [])
    assert prepared[0]["role"] == "system"
    assert prepared[-1] == {"role": "user", "content": "letzte frage"}
    assert len(prepared) < len(messages) + 1


def test_engine_status_and_missing_binary(tmp_path: Path) -> None:
    engine = _engine_without_model(tmp_path)
    status = engine.status()
    assert status["state"] == "stopped"
    assert status["loaded"] is False
    assert status["workspace"] == "ws"
    result = engine.start(wait=True)
    assert result["state"] == "error"
    assert "nicht gefunden" in (result["error"] or "")
    assert engine.stop()["state"] == "stopped"


def test_engine_settings_updates_and_persists(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    (root / "config").mkdir(parents=True)
    config = {
        "engine": "llama.cpp",
        "llama_server": "missing.exe",
        "model": "missing.gguf",
        "host": "127.0.0.1",
        "port": 8099,
        "context_size": 4096,
        "gpu_layers": 36,
        "vram_budget_gb": 3.45,
        "ram_budget_gb": 4.0,
        "threads": 6,
        "workspace": "ws",
        "log": "llama.log",
    }
    config_path = root / "config" / "engine.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    engine = LlamaEngine(root, config=config)

    settings = engine.settings()
    assert settings["vram_total_gb"] == 4.0
    assert settings["gpu_layers"] == 36
    assert settings["context_size"] == 4096
    assert settings["flash_attention"] is True

    result = engine.update_settings(vram_budget_gb=3.0, ram_budget_gb=2.5)
    assert result["restarted"] is False
    assert result["rolled_back"] is False
    assert result["settings"]["gpu_layers"] == 30
    assert result["settings"]["context_size"] == 2560
    assert engine.context_size == 2560
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["gpu_layers"] == 30
    assert saved["context_size"] == 2560
    assert saved["ram_budget_gb"] == 2.5

    with pytest.raises(ValueError):
        engine.update_settings(ram_budget_gb=99)
    with pytest.raises(ValueError):
        engine.update_settings(gpu_layers=37)
    assert engine.context_size == 2560

    command = engine._command()
    assert "-fa" in command
    assert command[command.index("-fa") + 1] == "on"
    assert command[command.index("-c") + 1] == "2560"


def test_engine_settings_rollback_when_restart_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine_without_model(tmp_path)
    engine.config["gpu_layers"] = 36
    engine.config["vram_budget_gb"] = 3.45

    class AliveProc:
        def poll(self) -> None:
            return None

    engine._proc = AliveProc()  # type: ignore[assignment]
    calls: List[str] = []
    starts = [{"state": "error", "error": "CUDA out of memory"}, {"state": "ready", "loaded": True}]

    def fake_stop() -> Dict[str, Any]:
        calls.append("stop")
        engine._proc = None
        return engine.status()

    def fake_start(wait: bool = True) -> Dict[str, Any]:
        calls.append("start")
        return starts.pop(0)

    monkeypatch.setattr(engine, "stop", fake_stop)
    monkeypatch.setattr(engine, "start", fake_start)

    result = engine.update_settings(vram_budget_gb=1.0)
    assert result["restarted"] is True
    assert result["rolled_back"] is True
    assert "CUDA out of memory" in result["error"]
    assert result["settings"]["gpu_layers"] == 36
    assert engine.config["gpu_layers"] == 36
    assert engine.context_size == 4096
    assert calls == ["stop", "start", "stop", "start"]


def test_engine_refuses_occupied_port(tmp_path: Path) -> None:
    engine = _engine_without_model(tmp_path)
    engine._server_responding = lambda timeout=0.4: True  # type: ignore[method-assign]
    result = engine.start(wait=True)
    assert result["state"] == "error"
    assert "Port 8099" in (result["error"] or "")
    assert "belegt" in (result["error"] or "")
    assert engine.stop()["state"] == "stopped"


def _fake_stream(parts: List[str]):
    def stream(payload: Dict[str, Any]):
        for part in parts:
            yield {"choices": [{"delta": {"content": part}}]}
        yield {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 123, "completion_tokens": len(parts)},
        }
    return stream


def _tool_loop_engine(tmp_path: Path) -> LlamaEngine:
    engine = _engine_without_model(tmp_path)
    engine.ensure_ready = lambda timeout=None: None  # type: ignore[method-assign]
    return engine


def test_tool_loop_write_file_requires_approval(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    calls: List[Dict[str, Any]] = []
    plans = [
        _fake_stream([
            "<tool_call>\n{\"name\": \"write_file\", \"arguments\": ",
            "{\"path\": \"notiz.txt\", \"content\": \"Hallo!\"}}</tool_call>",
        ]),
        _fake_stream(["Fertig", ", geschrieben."]),
    ]

    def stream(payload: Dict[str, Any]):
        calls.append(payload)
        return plans[len(calls) - 1](payload)

    engine._stream_completion = stream  # type: ignore[method-assign]
    waits: List[bool] = []

    def fake_wait(approval_id: str, timeout: float = 180.0) -> bool:
        waits.append(True)
        return True

    engine.approvals.wait = fake_wait  # type: ignore[method-assign]
    request = ChatRequest(messages=[ChatMessage(role="user", content="Schreibe notiz.txt")], max_new_tokens=128)
    events = list(engine.chat_events(request.messages, request))

    types = [e["type"] for e in events]
    assert "approval_request" in types
    approval = next(e for e in events if e["type"] == "approval_request")
    assert approval["tool"] == "write_file"
    assert approval["arguments"] == {"path": "notiz.txt", "content": "Hallo!"}
    tool_events = [e for e in events if e["type"] == "tool"]
    assert tool_events[0]["status"] == "started"
    assert tool_events[-1]["status"] == "done"
    assert "erstellt" in tool_events[-1]["result"]
    change = tool_events[-1]["change"]
    assert change is not None
    assert change["path"] == "notiz.txt"
    assert change["action"] == "created"
    assert change["added"] == 1
    assert change["diff"][0]["t"] == "add"
    assert tool_events[0]["call_id"] == tool_events[-1]["call_id"]
    assert waits == [True]
    assert (engine.workspace.root / "notiz.txt").read_text(encoding="utf-8") == "Hallo!"
    assert len(calls) == 2
    assert calls[0]["max_tokens"] >= 2048
    last_messages = calls[1]["messages"]
    assert last_messages[-2]["role"] == "assistant"
    assert "write_file" in last_messages[-2]["content"]
    assert "TOOL_RESULT (write_file)" in last_messages[-1]["content"]
    done = events[-1]
    assert done["type"] == "done"
    assert done["text"] == "Fertig, geschrieben."
    assert done["tools"] == ["write_file"]
    assert done["prompt_tokens"] == 123


def test_tool_loop_handles_truncated_tool_call(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    calls: List[Dict[str, Any]] = []

    def stream(payload: Dict[str, Any]):
        calls.append(payload)
        yield {
            "choices": [
                {
                    "delta": {
                        "content": '<tool_call>\n{"name": "write_file", "arguments": {"path": "gross.html", "content": "<!DOCTYPE html>'
                    }
                }
            ]
        }
        yield {
            "choices": [{"delta": {}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 80, "completion_tokens": 512},
        }

    engine._stream_completion = stream  # type: ignore[method-assign]
    request = ChatRequest(messages=[ChatMessage(role="user", content="Erstelle gross.html")], max_new_tokens=64)
    events = list(engine.chat_events(request.messages, request))

    assert calls[0]["max_tokens"] >= 2048
    assert not (engine.workspace.root / "gross.html").exists()
    assert not any(e["type"] == "approval_request" for e in events)
    assert not any(e["type"] == "tool" for e in events)
    streamed = "".join(e["text"] for e in events if e["type"] == "token")
    assert "nicht ausgefuehrt" in streamed
    assert "<tool_call>" not in streamed
    done = events[-1]
    assert done["type"] == "done"
    assert done["finish_reason"] == "tool_truncated"
    assert done["tools"] == []


def test_tool_loop_parses_tool_call_after_preamble(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    plans = [
        _fake_stream([
            "Klar, ich lege die Datei an.\n",
            '<tool_call>{"name": "write_file", "arguments": {"path": "notiz.txt", "content": "Hi"}}</tool_call>',
        ]),
        _fake_stream(["Datei ist da."]),
    ]
    calls: List[Dict[str, Any]] = []

    def stream(payload: Dict[str, Any]):
        calls.append(payload)
        return plans[len(calls) - 1](payload)

    engine._stream_completion = stream  # type: ignore[method-assign]
    engine.approvals.wait = lambda approval_id, timeout=180.0: True  # type: ignore[method-assign]
    request = ChatRequest(messages=[ChatMessage(role="user", content="Lege notiz.txt an")], max_new_tokens=64)
    events = list(engine.chat_events(request.messages, request))

    assert (engine.workspace.root / "notiz.txt").read_text(encoding="utf-8") == "Hi"
    assert any(e["type"] == "approval_request" for e in events)
    done = events[-1]
    assert done["tools"] == ["write_file"]
    assert "Datei ist da." in done["text"]
    assert "<tool_call>" not in done["text"]


def test_tool_loop_denied_write_does_not_touch_file(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    plans = [
        _fake_stream(['<tool_call>{"name": "delete_file", "arguments": {"path": "weg.txt"}}</tool_call>']),
        _fake_stream(["Ok, ich loesche nichts."]),
    ]
    calls: List[Dict[str, Any]] = []

    def stream(payload: Dict[str, Any]):
        calls.append(payload)
        return plans[len(calls) - 1](payload)

    engine._stream_completion = stream  # type: ignore[method-assign]
    (engine.workspace.root / "weg.txt").write_text("bleibt", encoding="utf-8")
    engine.approvals.wait = lambda approval_id, timeout=180.0: False  # type: ignore[method-assign]
    request = ChatRequest(messages=[ChatMessage(role="user", content="Loesche weg.txt")], max_new_tokens=64)
    events = list(engine.chat_events(request.messages, request))

    assert (engine.workspace.root / "weg.txt").exists()
    done_tool = [e for e in events if e["type"] == "tool"][-1]
    assert done_tool["status"] == "denied"
    assert "abgelehnt" in done_tool["result"]
    assert "abgelehnt" in calls[1]["messages"][-1]["content"]
    assert events[-1]["type"] == "done"
    assert events[-1]["tools"] == ["delete_file"]


def test_tool_loop_read_file_runs_without_approval(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    (engine.workspace.root / "notiz.txt").write_text("geheimer inhalt", encoding="utf-8")
    plans = [
        _fake_stream(['<tool_call>{"name": "read_file", "arguments": {"path": "ws/notiz.txt"}}</tool_call>']),
        _fake_stream(["Der Inhalt ist da."]),
    ]
    calls: List[Dict[str, Any]] = []

    def stream(payload: Dict[str, Any]):
        calls.append(payload)
        return plans[len(calls) - 1](payload)

    engine._stream_completion = stream  # type: ignore[method-assign]

    def fail_wait(*args: Any, **kwargs: Any) -> bool:
        raise AssertionError("read_file darf keine Freigabe anfordern")

    engine.approvals.wait = fail_wait  # type: ignore[method-assign]
    request = ChatRequest(messages=[ChatMessage(role="user", content="Lies notiz.txt")], max_new_tokens=64)
    events = list(engine.chat_events(request.messages, request))

    assert not any(e["type"] == "approval_request" for e in events)
    done_tool = [e for e in events if e["type"] == "tool"][-1]
    assert done_tool["status"] == "done"
    assert "geheimer inhalt" in done_tool["result"]
    assert "geheimer inhalt" in calls[1]["messages"][-1]["content"]
    assert events[-1]["text"] == "Der Inhalt ist da."


def test_tool_loop_native_tool_call_forced_for_action(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    args = json.dumps({"path": "notiz.txt", "content": "Hallo"}, ensure_ascii=False)
    plans = [
        _fake_native_stream("write_file", args),
        _fake_stream(["Datei angelegt."]),
    ]
    calls: List[Dict[str, Any]] = []

    def stream(payload: Dict[str, Any]):
        calls.append(payload)
        return plans[len(calls) - 1](payload)

    engine._stream_completion = stream  # type: ignore[method-assign]
    engine.approvals.wait = lambda approval_id, timeout=180.0: True  # type: ignore[method-assign]
    request = ChatRequest(
        messages=[ChatMessage(role="user", content="Erstelle eine Notiz mit dem Inhalt Hallo")],
        max_new_tokens=64,
    )
    events = list(engine.chat_events(request.messages, request))

    assert calls[0]["tool_choice"] == "required"
    assert calls[0]["temperature"] == 0.25
    assert any(tool["function"]["name"] == "write_file" for tool in calls[0]["tools"])
    assert calls[1]["tool_choice"] == "auto"
    assert calls[1]["temperature"] == 0.7
    done_tool = [e for e in events if e["type"] == "tool"][-1]
    assert done_tool["status"] == "done"
    assert (engine.workspace.root / "notiz.txt").read_text(encoding="utf-8") == "Hallo"
    assert events[-1]["type"] == "done"
    assert events[-1]["tools"] == ["write_file"]
    assert events[-1]["text"] == "Datei angelegt."


def test_tool_loop_forced_action_retries_plain_text(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    args = json.dumps({"path": "notiz.txt", "content": "Hi"}, ensure_ascii=False)
    plans = [
        _fake_stream(["Ich wuerde die Datei so erstellen: ..."]),
        _fake_native_stream("write_file", args),
        _fake_stream(["Fertig."]),
    ]
    calls: List[Dict[str, Any]] = []

    def stream(payload: Dict[str, Any]):
        snapshot = dict(payload)
        snapshot["messages"] = list(payload["messages"])
        calls.append(snapshot)
        return plans[len(calls) - 1](payload)

    engine._stream_completion = stream  # type: ignore[method-assign]
    engine.approvals.wait = lambda approval_id, timeout=180.0: True  # type: ignore[method-assign]
    request = ChatRequest(
        messages=[ChatMessage(role="user", content="Schreibe eine Datei notiz.txt")],
        max_new_tokens=64,
    )
    events = list(engine.chat_events(request.messages, request))

    assert len(calls) == 3
    assert calls[0]["tool_choice"] == "required"
    assert calls[1]["tool_choice"] == "required"
    assert calls[2]["tool_choice"] == "auto"
    assert "kein Tool aufgerufen" in calls[1]["messages"][-1]["content"]
    assert (engine.workspace.root / "notiz.txt").read_text(encoding="utf-8") == "Hi"
    assert events[-1]["tools"] == ["write_file"]
    assert "Ich wuerde die Datei" not in events[-1]["text"]
    assert events[-1]["text"] == "Fertig."


def test_tool_loop_normal_question_does_not_force_tool(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    plans = [_fake_stream(["4"])]
    calls: List[Dict[str, Any]] = []

    def stream(payload: Dict[str, Any]):
        calls.append(payload)
        return plans[len(calls) - 1](payload)

    engine._stream_completion = stream  # type: ignore[method-assign]
    request = ChatRequest(
        messages=[ChatMessage(role="user", content="Was ist 2+2?")],
        max_new_tokens=16,
    )
    events = list(engine.chat_events(request.messages, request))

    assert len(calls) == 1
    assert calls[0]["tool_choice"] == "auto"
    assert events[-1]["text"] == "4"
    assert events[-1]["tools"] == []


# ------------------------------------------------------------ uploaded images
PNG_1X1 = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d4944415478da6360000002000154a24f5d0000000049454e44ae426082"
    )
).decode("ascii")


def test_save_uploaded_images(tmp_path: Path) -> None:
    names = save_uploaded_images([f"data:image/png;base64,{PNG_1X1}"], tmp_path)
    assert len(names) == 1
    assert names[0].endswith(".png")
    assert (tmp_path / names[0]).is_file()


@pytest.mark.parametrize(
    "images",
    [
        ["data:image/png;base64,!!!notbase64!!!"],
        ["data:text/plain;base64,aGVsbG8="],
        ["data:image/png;base64," + base64.b64encode(b"kein bild").decode("ascii")],
        ["data:image/png;base64," + PNG_1X1] * 5,
        [123],  # type: ignore[list-item]
    ],
)
def test_save_uploaded_images_rejects_bad_input(tmp_path: Path, images: list) -> None:
    with pytest.raises(ValueError):
        save_uploaded_images(images, tmp_path)


# ----------------------------------------------------------------- llama mode
class FakeEngine:
    def __init__(self, tmp_path: Path, events: List[Dict[str, Any]] | None = None) -> None:
        self.config = {"uploads": str(tmp_path / "uploads"), "workspace": "workspace"}
        self.approvals = ApprovalRegistry()
        self.events = events or [
            {"type": "token", "text": "Hallo "},
            {"type": "token", "text": "Welt"},
            {
                "type": "done",
                "text": "Hallo Welt",
                "finish_reason": "stop",
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "elapsed_seconds": 0.5,
                "tokens_per_second": 4.0,
                "tools": ["write_file"],
            },
        ]
        self.calls: List[Dict[str, Any]] = []
        self.last_settings_update: Dict[str, Any] | None = None
        self._state = "ready"
        self.project_root = tmp_path
        self.workspace = Workspace(tmp_path / "workspace")
        self.workspace_rel = self.workspace.root.relative_to(tmp_path).as_posix()

    def set_workspace(self, folder: Any) -> str:
        if not folder or not str(folder).strip():
            self.workspace = Workspace(self.project_root / "workspace")
        else:
            if not Path(folder).is_dir():
                from backend.app.services.workspace import WorkspaceError

                raise WorkspaceError(f"Ordner nicht gefunden: {folder}")
            self.workspace = Workspace(Path(folder))
        try:
            self.workspace_rel = self.workspace.root.relative_to(self.project_root).as_posix()
        except ValueError:
            self.workspace_rel = self.workspace.root.as_posix()
        return self.workspace_rel

    @property
    def is_loaded(self) -> bool:
        return self._state == "ready"

    def status(self) -> Dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "state": self._state,
            "engine": "llama.cpp (Vulkan)",
            "model_name": "Fake",
            "checkpoint": "models/fake.gguf",
            "max_seq_len": 4096,
            "workspace": "workspace",
            "default_checkpoint": "models/fake.gguf",
            "error": None,
        }

    def load(self, _checkpoint: Any = None) -> Dict[str, Any]:
        self._state = "ready"
        return self.status()

    def unload(self) -> Dict[str, Any]:
        self._state = "stopped"
        return self.status()

    def try_load_default(self) -> bool:
        return True

    def settings(self) -> Dict[str, Any]:
        return {
            "gpu_layers": 36,
            "max_gpu_layers": 36,
            "context_size": 4096,
            "min_context_size": 512,
            "max_context_size": 8192,
            "threads": 6,
            "vram_total_gb": 4.0,
            "vram_budget_gb": 3.45,
            "vram_estimate_gb": 3.45,
            "ram_total_gb": 32.0,
            "ram_budget_gb": 4.0,
            "ram_min_gb": 0.5,
            "ram_max_gb": 8.0,
            "flash_attention": True,
            "state": self._state,
        }

    def update_settings(self, **kwargs: Any) -> Dict[str, Any]:
        self.last_settings_update = kwargs
        return {
            "restarted": True,
            "rolled_back": False,
            "settings": self.settings(),
            "status": self.status(),
        }

    def stop(self) -> Dict[str, Any]:
        return self.unload()

    def chat_events(
        self,
        messages: List[ChatMessage],
        request: ChatRequest,
        images: Any = None,
        workspace: Any = None,
    ):
        if workspace is not None:
            try:
                self.set_workspace(workspace)
            except Exception:  # noqa: BLE001
                self.set_workspace(None)
        self.calls.append(
            {"messages": messages, "request": request, "images": images, "workspace": self.workspace.root.as_posix()}
        )
        try:
            for event in self.events:
                yield event
        finally:
            pass


def _parse_sse(body: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for line in body.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def test_llama_chat_streams_and_saves_images(tmp_path: Path) -> None:
    engine = FakeEngine(tmp_path)
    store = ConversationStore(tmp_path / "chat.db")
    app = create_app(store=store, auto_load=False, engine=engine)
    with TestClient(app) as client:
        conversation = client.post("/api/conversations", json={"title": "Bild"}).json()
        response = client.post(
            "/api/chat",
            json={
                "conversation_id": conversation["id"],
                "messages": [{"role": "user", "content": "Was ist auf dem Bild?"}],
                "images": [f"data:image/png;base64,{PNG_1X1}"],
                "max_new_tokens": 64,
            },
        )
        assert response.status_code == 200
        events = _parse_sse(response.text)
        assert [e["type"] for e in events] == ["token", "token", "done"]
        done = events[-1]
        assert done["text"] == "Hallo Welt"
        assert done["conversation_id"] == conversation["id"]
        assert len(done["images"]) == 1

        upload = client.get(f"/api/uploads/{done['images'][0]}")
        assert upload.status_code == 200
        assert upload.headers["content-type"] == "image/png"
        assert client.get("/api/uploads/../chat.db").status_code == 404

        saved = client.get(f"/api/conversations/{conversation['id']}").json()
        roles = [m["role"] for m in saved["messages"]]
        assert roles == ["user", "assistant"]
        assert saved["messages"][0]["meta"]["images"] == done["images"]
        assert saved["messages"][1]["meta"]["tools"] == ["write_file"]
        assert client.get("/api/health").json()["engine"] == "llama"


def test_llama_chat_persists_tool_change_and_workspace_endpoints(tmp_path: Path) -> None:
    engine = FakeEngine(tmp_path)
    change = {
        "path": "src/app.py",
        "action": "updated",
        "summary": "Datei bearbeitet · +1 / -1 Zeile(n)",
        "added": 1,
        "removed": 1,
        "diff": [
            {"t": "del", "old": 1, "new": None, "text": "alt()"},
            {"t": "add", "old": None, "new": 1, "text": "neu()"},
        ],
        "truncated": False,
    }
    engine.events = [
        {"type": "tool", "call_id": "tool-1", "name": "write_file", "summary": "src/app.py", "status": "started", "arguments": {}},
        {"type": "tool", "call_id": "tool-1", "name": "write_file", "summary": "src/app.py", "status": "done", "result": "Datei aktualisiert: src/app.py", "change": change, "arguments": {}},
        {"type": "token", "text": "Fertig."},
        {"type": "done", "text": "Fertig.", "finish_reason": "stop", "prompt_tokens": 10, "completion_tokens": 1, "elapsed_seconds": 0.2, "tokens_per_second": 5.0, "tools": ["write_file"]},
    ]
    engine.workspace.write_file("src/app.py", "neu()\n")
    store = ConversationStore(tmp_path / "chat.db")
    app = create_app(store=store, auto_load=False, engine=engine)
    with TestClient(app) as client:
        conversation = client.post("/api/conversations", json={"title": "Code"}).json()
        response = client.post(
            "/api/chat",
            json={
                "conversation_id": conversation["id"],
                "messages": [{"role": "user", "content": "Ändere app.py"}],
                "max_new_tokens": 64,
            },
        )
        assert response.status_code == 200
        events = _parse_sse(response.text)
        assert [e["type"] for e in events] == ["tool", "tool", "token", "done"]
        assert events[1]["change"]["diff"][1]["text"] == "neu()"

        saved = client.get(f"/api/conversations/{conversation['id']}").json()
        saved_events = saved["messages"][1]["meta"]["tool_events"]
        assert len(saved_events) == 1
        assert saved_events[0]["name"] == "write_file"
        assert saved_events[0]["change"]["path"] == "src/app.py"

        tree = client.get("/api/workspace/tree")
        assert tree.status_code == 200
        assert any(entry["path"] == "src/app.py" for entry in tree.json()["entries"])
        preview = client.get("/api/workspace/file", params={"path": "src/app.py"})
        assert preview.status_code == 200
        assert preview.json()["content"] == "neu()\n"
        assert client.get("/api/workspace/file", params={"path": "../chat.db"}).status_code == 400


def test_llama_chat_rejects_bad_image_with_400(tmp_path: Path) -> None:
    engine = FakeEngine(tmp_path)
    app = create_app(store=ConversationStore(tmp_path / "chat.db"), auto_load=False, engine=engine)
    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "Bild"}],
                "images": ["data:image/png;base64,AAAA"],
            },
        )
        assert response.status_code == 400
        assert "Bild" in response.json()["detail"]


def test_llama_engine_settings_endpoints(tmp_path: Path) -> None:
    engine = FakeEngine(tmp_path)
    app = create_app(store=ConversationStore(tmp_path / "chat.db"), auto_load=False, engine=engine)
    with TestClient(app) as client:
        data = client.get("/api/engine/settings")
        assert data.status_code == 200
        assert data.json()["gpu_layers"] == 36
        assert data.json()["vram_total_gb"] == 4.0

        response = client.post(
            "/api/engine/settings",
            json={"vram_budget_gb": 3.0, "ram_budget_gb": 2.5},
        )
        assert response.status_code == 200
        assert response.json()["restarted"] is True
        assert engine.last_settings_update == {
            "vram_budget_gb": 3.0,
            "ram_budget_gb": 2.5,
            "gpu_layers": None,
            "context_size": None,
            "threads": None,
        }
        assert client.post("/api/engine/settings", json={"ram_budget_gb": 99}).status_code == 422


def test_llama_approval_endpoints(tmp_path: Path) -> None:
    engine = FakeEngine(tmp_path)
    app = create_app(store=ConversationStore(tmp_path / "chat.db"), auto_load=False, engine=engine)
    with TestClient(app) as client:
        approval_id = engine.approvals.create("write_file", {"path": "a.txt", "content": "x"})
        assert client.post("/api/tools/approval", json={"id": "unknown", "approved": True}).status_code == 404
        response = client.post("/api/tools/approval", json={"id": approval_id, "approved": True})
        assert response.status_code == 200
        assert engine.approvals.wait(approval_id, timeout=1.0) is True
        status = client.get("/api/model/status").json()
        assert status["state"] == "ready"
        assert client.post("/api/model/unload").json()["state"] == "stopped"
        assert client.post("/api/model/load").json()["state"] == "ready"


def test_llama_chat_reports_engine_errors_as_sse(tmp_path: Path) -> None:
    class BrokenEngine(FakeEngine):
        def chat_events(self, messages, request, images=None, workspace=None):
            raise RuntimeError("Server nicht bereit")
            yield  # pragma: no cover

    engine = BrokenEngine(tmp_path)
    app = create_app(store=ConversationStore(tmp_path / "chat.db"), auto_load=False, engine=engine)
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"messages": [{"role": "user", "content": "Hi"}]})
        assert response.status_code == 200
        events = _parse_sse(response.text)
        assert events == [{"type": "error", "message": "Server nicht bereit"}]


def test_tool_loop_run_command_requires_approval_and_runs(tmp_path: Path) -> None:
    engine = _tool_loop_engine(tmp_path)
    plans = [
        _fake_stream(['<tool_call>{"name": "run_command", "arguments": {"command": "python -c \\"print(6*7)\\""}}</tool_call>']),
        _fake_stream(["Ergebnis ist 42."]),
    ]
    calls: List[Dict[str, Any]] = []

    def stream(payload: Dict[str, Any]):
        calls.append(payload)
        return plans[len(calls) - 1](payload)

    engine._stream_completion = stream  # type: ignore[method-assign]
    waited: List[bool] = []

    def approve(approval_id: str, timeout: float = 180.0) -> bool:
        waited.append(True)
        return True

    engine.approvals.wait = approve  # type: ignore[method-assign]
    request = ChatRequest(messages=[ChatMessage(role="user", content="Fuehre python aus")], max_new_tokens=64)
    events = list(engine.chat_events(request.messages, request))
    assert "approval_request" in [e["type"] for e in events]
    approval = next(e for e in events if e["type"] == "approval_request")
    assert approval["tool"] == "run_command"
    assert "6*7" in approval["summary"]
    tool_events = [e for e in events if e["type"] == "tool"]
    assert tool_events[-1]["status"] == "done"
    assert "Exit-Code: 0" in tool_events[-1]["result"]
    assert "42" in tool_events[-1]["result"]
    assert waited == [True]
    assert "TOOL_RESULT (run_command)" in calls[1]["messages"][-1]["content"]
    assert events[-1]["tools"] == ["run_command"]


def test_engine_set_workspace_outside_project_and_reset(tmp_path: Path) -> None:
    engine = _engine_without_model(tmp_path)
    outside = tmp_path / "external"
    outside.mkdir()
    relative = engine.set_workspace(str(outside))
    assert relative == outside.resolve().as_posix()
    assert engine.workspace.root == outside.resolve()
    assert str(outside.resolve()) in engine._system_prompt()
    assert engine.status()["workspace"] == outside.resolve().as_posix()
    reset = engine.set_workspace(None)
    assert reset == "ws"
    assert engine.workspace.root == (engine.project_root / "ws").resolve()


def test_conversation_workspace_is_per_chat(tmp_path: Path) -> None:
    engine = FakeEngine(tmp_path)
    store = ConversationStore(tmp_path / "chat.db")
    project_a = tmp_path / "project_a"
    project_b = tmp_path / "project_b"
    project_a.mkdir()
    project_b.mkdir()
    (project_a / "a.txt").write_text("A", encoding="utf-8")
    (project_b / "b.txt").write_text("B", encoding="utf-8")
    app = create_app(store=store, auto_load=False, engine=engine)
    with TestClient(app) as client:
        invalid = client.post(
            "/api/conversations", json={"title": "Bad", "workspace": str(tmp_path / "missing")}
        )
        assert invalid.status_code == 400
        chat_a = client.post(
            "/api/conversations", json={"title": "A", "workspace": str(project_a)}
        ).json()
        chat_b = client.post(
            "/api/conversations", json={"title": "B", "workspace": str(project_b)}
        ).json()
        assert chat_a["workspace"] == Workspace(project_a).root.as_posix()
        listing = {c["id"]: c for c in client.get("/api/conversations").json()["conversations"]}
        assert listing[chat_b["id"]]["workspace"] == Workspace(project_b).root.as_posix()

        info_a = client.get("/api/workspace", params={"conversation_id": chat_a["id"]}).json()
        assert info_a["current"] == Workspace(project_a).root.as_posix()
        tree_a = client.get("/api/workspace/tree", params={"conversation_id": chat_a["id"]}).json()
        assert [entry["path"] for entry in tree_a["entries"]] == ["a.txt"]

        info_b = client.get("/api/workspace", params={"conversation_id": chat_b["id"]}).json()
        assert info_b["current"] == Workspace(project_b).root.as_posix()
        preview_b = client.get(
            "/api/workspace/file", params={"path": "b.txt", "conversation_id": chat_b["id"]}
        ).json()
        assert preview_b["content"] == "B"

        moved = client.post(
            "/api/workspace/set", json={"path": str(project_a), "conversation_id": chat_b["id"]}
        )
        assert moved.status_code == 200
        assert moved.json()["current"] == Workspace(project_a).root.as_posix()
        updated = client.get(f"/api/conversations/{chat_b['id']}").json()
        assert updated["workspace"] == Workspace(project_a).root.as_posix()

        legacy = client.post("/api/conversations", json={"title": "Legacy"}).json()
        assert legacy["workspace"] is None
        legacy_info = client.get("/api/workspace", params={"conversation_id": legacy["id"]}).json()
        assert legacy_info["current"] == Workspace(tmp_path / "workspace").root.as_posix()

        assert client.get("/api/workspace", params={"conversation_id": 9999}).status_code == 404
        assert (
            client.post(
                "/api/workspace/set", json={"path": str(project_a), "conversation_id": 9999}
            ).status_code
            == 404
        )


def test_llama_chat_uses_conversation_workspace(tmp_path: Path) -> None:
    engine = FakeEngine(tmp_path)
    project_a = tmp_path / "project_a"
    project_b = tmp_path / "project_b"
    project_a.mkdir()
    project_b.mkdir()
    app = create_app(store=ConversationStore(tmp_path / "chat.db"), auto_load=False, engine=engine)
    with TestClient(app) as client:
        chat_a = client.post(
            "/api/conversations", json={"title": "A", "workspace": str(project_a)}
        ).json()
        chat_b = client.post(
            "/api/conversations", json={"title": "B", "workspace": str(project_b)}
        ).json()
        response = client.post(
            "/api/chat",
            json={
                "conversation_id": chat_b["id"],
                "messages": [{"role": "user", "content": "Hallo"}],
                "max_new_tokens": 16,
            },
        )
        assert response.status_code == 200
        assert engine.workspace.root == Workspace(project_b).root
        assert engine.calls[-1]["workspace"] == Workspace(project_b).root.as_posix()

        response = client.post(
            "/api/chat",
            json={
                "conversation_id": chat_a["id"],
                "messages": [{"role": "user", "content": "Hallo"}],
                "max_new_tokens": 16,
            },
        )
        assert response.status_code == 200
        assert engine.workspace.root == Workspace(project_a).root
        assert engine.calls[-1]["workspace"] == Workspace(project_a).root.as_posix()


def test_workspace_pick_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = FakeEngine(tmp_path)
    target = tmp_path / "chosen"
    target.mkdir()
    initial: List[Any] = []

    def fake_pick(initial_dir: Any = None, title: str = "") -> Any:
        initial.append(initial_dir)
        return target.resolve().as_posix()

    monkeypatch.setattr("backend.app.services.folder_picker.pick_directory", fake_pick)
    app = create_app(store=ConversationStore(tmp_path / "chat.db"), auto_load=False, engine=engine)
    with TestClient(app) as client:
        picked = client.post("/api/workspace/pick", json={"initial": str(target)})
        assert picked.status_code == 200
        assert picked.json() == {"cancelled": False, "path": target.resolve().as_posix()}
        assert Path(initial[0]).resolve() == target.resolve()

        monkeypatch.setattr(
            "backend.app.services.folder_picker.pick_directory", lambda *a, **k: None
        )
        cancelled = client.post("/api/workspace/pick", json={})
        assert cancelled.status_code == 200
        assert cancelled.json() == {"cancelled": True, "path": None}

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("kein Display")

        monkeypatch.setattr("backend.app.services.folder_picker.pick_directory", broken)
        failed = client.post("/api/workspace/pick", json={})
        assert failed.status_code == 501
        assert "Ordnerdialog" in failed.json()["detail"]


def test_workspace_set_and_browse_endpoints(tmp_path: Path) -> None:
    engine = FakeEngine(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    (target / "sub").mkdir()
    store = ConversationStore(tmp_path / "chat.db")
    app = create_app(store=store, auto_load=False, engine=engine)
    with TestClient(app) as client:
        info = client.get("/api/workspace")
        assert info.status_code == 200
        assert info.json()["roots"]
        browse = client.post("/api/workspace/browse", json={"path": str(target)})
        assert browse.status_code == 200
        assert any(d["name"] == "sub" for d in browse.json()["dirs"])
        assert "parent" in browse.json()
        moved = client.post("/api/workspace/set", json={"path": str(target)})
        assert moved.status_code == 200
        assert moved.json()["current"] == Workspace(target).root.as_posix()
        assert engine.workspace.root == Workspace(target).root
        assert client.post("/api/workspace/browse", json={"path": str(tmp_path / "fehlt")}).status_code == 400
        assert client.post("/api/workspace/set", json={"path": str(tmp_path / "fehlt")}).status_code == 400
        project_text = str(project)
        assert client.post("/api/workspace/set", json={"path": project_text}).status_code == 200
        assert client.get("/api/workspace/file", params={"path": "../chat.db"}).status_code == 400
