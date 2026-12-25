"""FastAPI backend for the local SWIFFERS app.

Endpoints:
    GET  /                              local web UI
    GET  /api/health
    GET  /api/model/status
    POST /api/model/load
    POST /api/model/unload
    GET  /api/workspace[/tree|/file]
    POST /api/workspace/pick|browse|set
    GET/POST /api/conversations
    GET/PATCH/DELETE /api/conversations/{id}
    POST /api/chat                      Server-Sent Events stream
"""

from __future__ import annotations

import base64
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

if TYPE_CHECKING:
    from backend.app.services.runtime import ModelRuntime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from backend.app.schemas import (
    ApprovalDecision,
    ChatMessage,
    ChatRequest,
    ConversationCreate,
    ConversationRename,
    EngineSettingsRequest,
    ModelLoadRequest,
    WorkspaceBrowseRequest,
    WorkspacePickRequest,
    WorkspaceSetRequest,
)
from backend.app.services import folder_picker
from backend.app.services.db import ConversationStore
from backend.app.services.workspace import WorkspaceError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_INDEX = PROJECT_ROOT / "desktop" / "web" / "index.html"
APP_VERSION = "0.4.0"

DATA_URL_RE = re.compile(r"^data:image/(png|jpeg|jpg|webp);base64,(.+)$", re.DOTALL)
UPLOAD_NAME_RE = re.compile(r"^[0-9a-f]{32}\.(png|jpg|webp)$")
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def save_uploaded_images(images: List[str], uploads_dir: Path) -> List[str]:
    if not images:
        return []
    if len(images) > 4:
        raise ValueError("Zu viele Bilder (maximal 4 pro Nachricht).")
    uploads = Path(uploads_dir)
    uploads.mkdir(parents=True, exist_ok=True)
    names: List[str] = []
    for url in images:
        match = DATA_URL_RE.match(url.strip()) if isinstance(url, str) else None
        if match is None:
            raise ValueError("Ungueltiges Bildformat (PNG, JPEG oder WebP als data-URL erwartet).")
        try:
            raw = base64.b64decode(match.group(2), validate=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("Bilddaten konnten nicht dekodiert werden.") from exc
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Bild ist leer oder zu gross (maximal 8 MB).")
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            ext = "png"
        elif raw[:3] == b"\xff\xd8\xff":
            ext = "jpg"
        elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            ext = "webp"
        else:
            raise ValueError("Bildformat nicht erkannt (PNG, JPEG oder WebP).")
        name = f"{uuid.uuid4().hex}.{ext}"
        (uploads / name).write_bytes(raw)
        names.append(name)
    return names


def _default_db_path() -> Path:
    env = os.environ.get("SWIFFERS_DB")
    return Path(env) if env else PROJECT_ROOT / "data" / "swiffers.db"


def _sse(payload: Dict[str, Any]) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def build_prompt(messages: List[ChatMessage]) -> str:
    if not messages:
        raise ValueError("messages must not be empty")
    if messages[-1].role != "user":
        raise ValueError("the last message must have role 'user'")
    lines: List[str] = []
    for message in messages:
        content = message.content.strip()
        if not content:
            raise ValueError("message content must not be empty")
        if message.role == "system":
            lines.append(f"System: {content}")
        elif message.role == "user":
            lines.append(f"Benutzer: {content}")
        else:
            lines.append(f"Assistent: {content}")
    return "\n".join(lines) + "\nAssistent:"


def fit_messages_to_context(
    messages: List[ChatMessage],
    max_new_tokens: int,
    context_limit: int,
    count_tokens: Callable[[str], int],
) -> str:
    reserve = max(1, min(max_new_tokens, max(1, context_limit // 2)))
    budget = context_limit - reserve
    system_messages = [m for m in messages if m.role == "system"]
    dialogue = [m for m in messages if m.role != "system"]
    last_tokens = 0
    for start in range(len(dialogue)):
        if dialogue[start].role != "user":
            continue
        candidate = system_messages + dialogue[start:]
        prompt = build_prompt(candidate)
        tokens = count_tokens(prompt)
        last_tokens = tokens
        if tokens <= budget:
            return prompt
    raise ValueError(
        f"Die Nachricht ist zu lang für das Modell: {last_tokens} Tokens, "
        f"verfügbar sind {budget} Tokens (Kontext {context_limit}). Bitte kürzen."
    )


def create_app(
    runtime: Optional[ModelRuntime] = None,
    store: Optional[ConversationStore] = None,
    *,
    auto_load: bool = True,
    device: Optional[str] = None,
    engine: Any = None,
) -> FastAPI:
    mode = "llama"
    if runtime is not None:
        mode = "swiffers"
    elif engine is None:
        from backend.app.services.llm_engine import LlamaEngine

        engine = LlamaEngine(PROJECT_ROOT)
    if mode == "swiffers":
        if runtime is None:
            from backend.app.services.runtime import ModelRuntime

            runtime = ModelRuntime(device=device or os.environ.get("SWIFFERS_DEVICE", "auto"))
    store = store or ConversationStore(_default_db_path())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_load:
            if mode == "llama":
                engine.try_load_default()
            else:
                runtime.try_load_default()
        try:
            yield
        finally:
            if mode == "llama":
                engine.stop()

    app = FastAPI(title="SWIFFERS Local API", version=APP_VERSION, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.runtime = runtime
    app.state.engine = engine
    app.state.mode = mode
    app.state.store = store

    # ------------------------------------------------------------------ UI/health
    @app.get("/", include_in_schema=False)
    def index():
        if WEB_INDEX.is_file():
            return FileResponse(
                WEB_INDEX,
                media_type="text/html; charset=utf-8",
                headers={"Cache-Control": "no-store, max-age=0"},
            )
        return JSONResponse(
            {"service": "swiffers-local", "message": "Web UI not found at desktop/web/index.html"}
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "swiffers-local",
            "version": APP_VERSION,
            "engine": mode,
            "model_loaded": engine.is_loaded if mode == "llama" else runtime.is_loaded,
        }

    # ------------------------------------------------------------------- model
    @app.get("/api/model/status")
    def model_status() -> Dict[str, Any]:
        if mode == "llama":
            return engine.status()
        return runtime.status()

    @app.post("/api/model/load")
    def model_load(request: Optional[ModelLoadRequest] = None) -> Dict[str, Any]:
        if mode == "llama":
            status = engine.load(None)
            if status.get("state") == "error":
                raise HTTPException(status_code=500, detail=status.get("error") or "Modellstart fehlgeschlagen")
            return status
        name = request.checkpoint if request is not None else None
        try:
            return runtime.load(name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"checkpoint could not be read: {exc}") from exc

    @app.post("/api/model/unload")
    def model_unload() -> Dict[str, Any]:
        if mode == "llama":
            return engine.unload()
        return runtime.unload()

    @app.get("/api/engine/settings")
    def engine_settings() -> Dict[str, Any]:
        if mode != "llama":
            raise HTTPException(status_code=404, detail="engine settings not available in this mode")
        return engine.settings()

    @app.post("/api/engine/settings")
    def engine_settings_update(request: EngineSettingsRequest) -> Dict[str, Any]:
        if mode != "llama":
            raise HTTPException(status_code=404, detail="engine settings not available in this mode")
        try:
            result = engine.update_settings(
                vram_budget_gb=request.vram_budget_gb,
                ram_budget_gb=request.ram_budget_gb,
                gpu_layers=request.gpu_layers,
                context_size=request.context_size,
                threads=request.threads,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if result.get("rolled_back"):
            raise HTTPException(status_code=500, detail=result.get("error") or "Engine-Neustart fehlgeschlagen")
        return result

    @app.post("/api/tools/approval")
    def tool_approval(decision: ApprovalDecision) -> Dict[str, Any]:
        if mode != "llama":
            raise HTTPException(status_code=404, detail="tool approvals not available in this mode")
        resolved = engine.approvals.resolve(decision.id, decision.approved)
        if not resolved:
            raise HTTPException(status_code=404, detail="approval request not found or expired")
        return {"ok": True}

    def _activate_conversation_workspace(conversation_id: Optional[int]) -> Optional[Dict[str, Any]]:
        if conversation_id is None:
            return None
        conversation = store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        try:
            engine.set_workspace(conversation.get("workspace") or None)
        except WorkspaceError:
            engine.set_workspace(None)
        return conversation

    def _workspace_payload() -> Dict[str, Any]:
        current = engine.workspace.root
        return {
            "current": current.as_posix(),
            "relative": engine.workspace_rel,
            "project_root": PROJECT_ROOT.as_posix(),
            "roots": _workspace_roots(),
            "is_project_root": current == PROJECT_ROOT,
        }

    def _workspace_roots() -> List[Dict[str, Any]]:
        roots: List[Dict[str, Any]] = []
        roots.append({"label": "Projektordner", "path": PROJECT_ROOT.as_posix(), "kind": "project"})
        roots.append({"label": "Workspace", "path": (PROJECT_ROOT / "workspace").resolve().as_posix(), "kind": "workspace"})
        home = Path.home()
        for name in ("Desktop", "Documents", "Downloads"):
            candidate = (home / name).resolve()
            if candidate.is_dir():
                roots.append({"label": name, "path": candidate.as_posix(), "kind": "user"})
        for drive in ("D:\\", "C:\\"):
            if Path(drive).is_dir():
                roots.append({"label": "Laufwerk " + drive, "path": drive, "kind": "drive"})
        return roots

    @app.get("/api/workspace")
    def workspace_info(conversation_id: Optional[int] = None) -> Dict[str, Any]:
        if mode != "llama":
            raise HTTPException(status_code=404, detail="workspace not available in this mode")
        _activate_conversation_workspace(conversation_id)
        return _workspace_payload()

    @app.post("/api/workspace/pick")
    def workspace_pick(request: Optional[WorkspacePickRequest] = None) -> Dict[str, Any]:
        if mode != "llama":
            raise HTTPException(status_code=404, detail="workspace not available in this mode")
        initial = (request.initial if request is not None else None) or engine.workspace.root.as_posix()
        try:
            selected = folder_picker.pick_directory(initial)
        except Exception as exc:  # noqa: BLE001 - dialog may be unavailable
            raise HTTPException(
                status_code=501, detail=f"Nativer Ordnerdialog nicht verfuegbar: {exc}"
            ) from exc
        if not selected:
            return {"cancelled": True, "path": None}
        return {"cancelled": False, "path": selected}

    @app.post("/api/workspace/browse")
    def workspace_browse(request: Optional[WorkspaceBrowseRequest] = None) -> Dict[str, Any]:
        if mode != "llama":
            raise HTTPException(status_code=404, detail="workspace not available in this mode")
        raw = (request.path if request is not None else None) or engine.workspace.root.as_posix()
        candidate = Path(raw).expanduser()
        try:
            candidate = candidate.resolve()
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"Pfad ungueltig: {exc}") from exc
        if not candidate.is_dir():
            raise HTTPException(status_code=400, detail=f"Ordner nicht gefunden: {raw}")
        dirs: List[Dict[str, Any]] = []
        try:
            for child in sorted(candidate.iterdir(), key=lambda p: p.name.lower()):
                try:
                    if child.is_dir() and not child.is_symlink():
                        dirs.append({"name": child.name, "path": child.as_posix()})
                except OSError:
                    continue
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"Ordner nicht lesbar: {exc}") from exc
        parent = candidate.parent
        return {
            "path": candidate.as_posix(),
            "parent": parent.as_posix() if parent != candidate else None,
            "dirs": dirs[:300],
            "is_drive_root": parent == candidate,
            "is_project_root": candidate == PROJECT_ROOT,
        }

    @app.post("/api/workspace/set")
    def workspace_set(request: WorkspaceSetRequest) -> Dict[str, Any]:
        if mode != "llama":
            raise HTTPException(status_code=404, detail="workspace not available in this mode")
        if request.conversation_id is not None and store.get_conversation(request.conversation_id) is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        try:
            relative = engine.set_workspace(request.path)
        except WorkspaceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if request.conversation_id is not None:
            stored = engine.workspace.root.as_posix() if request.path and str(request.path).strip() else None
            store.set_conversation_workspace(request.conversation_id, stored)
        return {
            "ok": True,
            "current": engine.workspace.root.as_posix(),
            "relative": relative,
            "conversation_id": request.conversation_id,
        }

    @app.get("/api/workspace/tree")
    def workspace_tree(conversation_id: Optional[int] = None) -> Dict[str, Any]:
        if mode != "llama":
            raise HTTPException(status_code=404, detail="workspace not available in this mode")
        _activate_conversation_workspace(conversation_id)
        try:
            return engine.workspace.list_tree()
        except WorkspaceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/workspace/file")
    def workspace_file(path: str, conversation_id: Optional[int] = None):
        if mode != "llama":
            raise HTTPException(status_code=404, detail="workspace not available in this mode")
        _activate_conversation_workspace(conversation_id)
        try:
            return engine.workspace.preview_file(path)
        except WorkspaceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/uploads/{name}")
    def get_upload(name: str):
        if mode != "llama" or not UPLOAD_NAME_RE.match(name):
            raise HTTPException(status_code=404, detail="upload not found")
        uploads_dir = (PROJECT_ROOT / engine.config.get("uploads", "data/uploads")).resolve()
        path = uploads_dir / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="upload not found")
        media = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}[name.rsplit(".", 1)[1]]
        return FileResponse(path, media_type=media)

    # ----------------------------------------------------------- conversations
    @app.get("/api/conversations")
    def list_conversations() -> Dict[str, Any]:
        return {"conversations": store.list_conversations()}

    @app.post("/api/conversations", status_code=201)
    def create_conversation(request: Optional[ConversationCreate] = None) -> Dict[str, Any]:
        title = request.title if request is not None else None
        workspace = None
        requested_workspace = request.workspace if request is not None else None
        if mode == "llama" and requested_workspace and str(requested_workspace).strip():
            try:
                engine.set_workspace(requested_workspace)
            except WorkspaceError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            workspace = engine.workspace.root.as_posix()
        return store.create_conversation(title, workspace=workspace)

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation(conversation_id: int) -> Dict[str, Any]:
        conversation = store.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        return conversation

    @app.patch("/api/conversations/{conversation_id}")
    def rename_conversation(conversation_id: int, request: ConversationRename) -> Dict[str, Any]:
        try:
            updated = store.rename_conversation(conversation_id, request.title)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="conversation not found")
        return {"ok": True}

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: int) -> Dict[str, Any]:
        if not store.delete_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="conversation not found")
        return {"ok": True}

    # -------------------------------------------------------------------- chat
    @app.post("/api/chat")
    def chat(request: ChatRequest):
        try:
            build_prompt(request.messages)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        conversation = None
        if request.conversation_id is not None:
            conversation = store.get_conversation(request.conversation_id)
            if conversation is None:
                raise HTTPException(status_code=404, detail="conversation not found")

        if mode == "llama":
            try:
                saved_images = save_uploaded_images(
                    request.images, PROJECT_ROOT / engine.config.get("uploads", "data/uploads")
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            user_text = request.messages[-1].content.strip()
            conversation_workspace = None
            if conversation is not None:
                conversation_workspace = conversation.get("workspace") or ""

            def llama_stream():
                if request.conversation_id is not None:
                    meta = {"images": saved_images} if saved_images else None
                    store.add_message(request.conversation_id, "user", user_text, meta=meta)
                events = None
                tool_events: List[Dict[str, Any]] = []
                try:
                    events = engine.chat_events(
                        request.messages,
                        request,
                        request.images,
                        workspace=conversation_workspace,
                    )
                    for event in events:
                        etype = event.get("type")
                        if etype == "token":
                            yield _sse(event)
                        elif etype == "tool":
                            if event.get("status") != "started":
                                tool_events.append(
                                    {
                                        "call_id": event.get("call_id"),
                                        "name": event.get("name"),
                                        "summary": event.get("summary", ""),
                                        "status": event.get("status"),
                                        "result": event.get("result", ""),
                                        "change": event.get("change"),
                                    }
                                )
                            yield _sse(event)
                        elif etype == "approval_request":
                            yield _sse(event)
                        elif etype == "done":
                            if request.conversation_id is not None:
                                assistant_meta: Dict[str, Any] = {
                                    "finish_reason": event["finish_reason"],
                                    "completion_tokens": event["completion_tokens"],
                                    "prompt_tokens": event["prompt_tokens"],
                                    "tokens_per_second": event["tokens_per_second"],
                                    "elapsed_seconds": event["elapsed_seconds"],
                                    "tools": event.get("tools", []),
                                }
                                if tool_events:
                                    assistant_meta["tool_events"] = tool_events
                                store.add_message(
                                    request.conversation_id,
                                    "assistant",
                                    event["text"],
                                    meta=assistant_meta,
                                    token_count=event["completion_tokens"],
                                )
                            payload = dict(event)
                            payload["conversation_id"] = request.conversation_id
                            payload["images"] = saved_images
                            yield _sse(payload)
                except Exception as exc:  # noqa: BLE001 - errors must reach the client
                    yield _sse({"type": "error", "message": str(exc)})
                finally:
                    if events is not None:
                        try:
                            events.close()
                        except Exception:  # noqa: BLE001
                            pass

            return StreamingResponse(
                llama_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        from core.inference import GenerationConfig

        try:
            generation_config = GenerationConfig(
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                seed=request.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        user_text = request.messages[-1].content.strip()

        def event_stream():
            if not runtime.is_loaded:
                yield _sse(
                    {
                        "type": "error",
                        "message": "Kein Modell geladen. Bitte zuerst ein Checkpoint laden.",
                    }
                )
                return

            limit = runtime.context_limit()
            if limit is None:
                yield _sse({"type": "error", "message": "Kein Modell geladen."})
                return
            try:
                active_prompt = fit_messages_to_context(
                    request.messages,
                    generation_config.max_new_tokens,
                    limit,
                    runtime.count_tokens,
                )
            except ValueError as exc:
                yield _sse({"type": "error", "message": str(exc)})
                return

            if request.conversation_id is not None:
                store.add_message(request.conversation_id, "user", user_text)

            stream = None
            try:
                stream = runtime.stream_chat(active_prompt, generation_config)
                for event in stream:
                    if event["type"] == "token":
                        yield _sse(event)
                    elif event["type"] == "done":
                        if request.conversation_id is not None:
                            store.add_message(
                                request.conversation_id,
                                "assistant",
                                event["text"],
                                meta={
                                    "finish_reason": event["finish_reason"],
                                    "completion_tokens": event["completion_tokens"],
                                    "prompt_tokens": event["prompt_tokens"],
                                    "tokens_per_second": event["tokens_per_second"],
                                    "elapsed_seconds": event["elapsed_seconds"],
                                },
                                token_count=event["completion_tokens"],
                            )
                        done_payload = dict(event)
                        done_payload["conversation_id"] = request.conversation_id
                        yield _sse(done_payload)
            except Exception as exc:  # noqa: BLE001 - errors must reach the client
                yield _sse({"type": "error", "message": str(exc)})
            finally:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:  # noqa: BLE001
                        pass

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
