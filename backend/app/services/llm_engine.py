"""Local llama.cpp engine (llama-server subprocess) with images and file tools."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import httpx

from backend.app.schemas import ChatMessage, ChatRequest
from backend.app.services.approvals import ApprovalRegistry
from backend.app.services.workspace import COMMAND_TOOL, TOOL_NAMES, WRITE_TOOLS, Workspace, WorkspaceError

ENGINE_VERSION = "llama.cpp"

TOOL_PROTOCOL = """\
Du bist SWIFFERS, ein lokaler KI-Assistent. Antworte in der Sprache des Nutzers (meist Deutsch). Angehaengte Bilder kannst du sehen.
WICHTIG: Wenn der Nutzer eine Datei-, Ordner- oder Kommandoaktion verlangt (erstellen, schreiben, bauen, bearbeiten, aendern, ersetzen, ergaenzen, loeschen, lesen, auflisten, Ordner waehlen, Befehl ausfuehren), MUSST du immer sofort das passende Tool aufrufen. Gib Code oder Dateiinhalte NICHT als normale Antwort oder Markdown-Block aus und beschreibe nicht nur, was du tun wuerdest. Bei "Erstelle ..." oder "Baue ..." ohne Dateinamen waehle selbst einen sinnvollen Dateinamen und rufe write_file auf. Zum Bearbeiten bestehender Dateien rufe zuerst read_file auf, wenn du den aktuellen Inhalt nicht sicher kennst, und dann replace_in_file mit exakt kopiertem alt-Text (oder write_file mit dem kompletten neuen Inhalt); erfinde keinen alten Text. Bei normalen Fragen, Erklaerungen und Bildbeschreibungen antworte direkt ohne Tool.
Dateien bearbeitest du nur im aktuell gewaehlten Arbeitsordner (`workspace`). Tools:
- list_files {"path": ".", "max_depth": 3} (Ordner auflisten)
- read_file {"path": "datei.txt", "start_line": 1, "max_lines": 400}
- write_file {"path": "ordner/datei.txt", "content": "..."} (Bestaetigung noetig; Ordner werden automatisch angelegt)
- replace_in_file {"path": "datei.txt", "old": "...", "new": "..."} (Bestaetigung noetig)
- delete_file {"path": "datei.txt"} (Bestaetigung noetig)
- run_command {"command": "python --version", "timeout": 60} (Bestaetigung noetig; fuehrt einen Shell-Befehl im Arbeitsordner aus)
Regeln: Pfade sind relativ zum aktuellen Arbeitsordner, Unterordner wie `src/app.py` sind erlaubt, `..` und absolute Pfade sind verboten. Hoechstens ein Tool pro Antwort, TOOL_RESULT abwarten, keine Dateiinhalte oder Befehlsausgaben erfinden. Schreibe Dateiinhalte kompakt und ohne Wiederholungen; bei sehr grossen Dateien beginne mit einer kompakten Version, die du in weiteren Runden ergaenst. Fuer Befehle nutze `run_command` (z. B. `dir`, `python -m pytest`, `npm test`, `git status`) und keine Shell-Syntax in anderen Tools. Nach einem Befehl das Ergebnis erklaeren; bei Fehlern Exit-Code und Ausgabe auswerten. Ohne Tool direkt antworten."""

NATIVE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "Listet Dateien und Ordner im Arbeitsordner auf.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relativer Ordnerpfad, Standard '.'"},
                    "max_depth": {"type": "integer", "description": "Maximale Tiefe (Standard 3)"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Liest eine Textdatei im Arbeitsordner zeilenweise.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relativer Dateipfad"},
                    "start_line": {"type": "integer", "description": "Erste Zeile (Standard 1)"},
                    "max_lines": {"type": "integer", "description": "Maximale Zeilen (Standard 400)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Erstellt oder ueberschreibt eine Textdatei im Arbeitsordner (Bestaetigung erforderlich). Immer nutzen, wenn der Nutzer eine Datei erstellen, schreiben oder bauen will; Code nicht nur als Text ausgeben.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relativer Dateipfad, z. B. 'spiel.html' oder 'src/app.py'"},
                    "content": {"type": "string", "description": "Vollstaendiger Dateiinhalt"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "replace_in_file",
            "description": "Ersetzt vorhandenen Text in einer Datei im Arbeitsordner (Bestaetigung erforderlich).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relativer Dateipfad"},
                    "old": {"type": "string", "description": "Zu ersetzender Text"},
                    "new": {"type": "string", "description": "Neuer Text"},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Loescht eine Datei im Arbeitsordner (Bestaetigung erforderlich).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relativer Dateipfad"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Fuehrt einen Shell-Befehl im Arbeitsordner aus (Bestaetigung erforderlich).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Auszufuehrender Shell-Befehl"},
                    "timeout": {"type": "integer", "description": "Timeout in Sekunden (Standard 60)"},
                },
                "required": ["command"],
            },
        },
    },
]

APPROVAL_TOOLS = WRITE_TOOLS | {COMMAND_TOOL}
TOOL_MIN_MAX_TOKENS = 3072
TOOL_TAG = "<tool_call>"
VRAM_TOTAL_GB = 4.0
VRAM_BASE_GB = 0.75
VRAM_PER_LAYER_GB = 0.075
MAX_GPU_LAYERS = 36
MIN_CONTEXT_SIZE = 512
MAX_CONTEXT_SIZE = 8192


def total_ram_gb() -> float:
    try:
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return float(status.ullTotalPhys) / (1024 ** 3)
    except Exception:  # noqa: BLE001
        pass
    return 0.0

_QUESTION_START_RE = re.compile(
    r"^(was|wie|warum|wieso|weshalb|wer|wo|wann|woher|wohin|welch\w*|erkl[aä]r\w*|beschreib\w*|erz[aä]hl\w*|vergleich\w*|fasse\w*)\b"
)
_ACTION_RE = re.compile(
    r"(?<![\wäöüß])("
    r"erstelle\w*|erstellen|erzeug\w*|schreib\w*|speicher\w*|anlegen|leg\s+.{0,60}?\ban\b|lege\s+.{0,60}?\ban\b|"
    r"bau\w*|mach\w*|bearbeit\w*|editier\w*|aendere\w*|ändere\w*|aendern|ändern|ersetze\w*|ersetzen|"
    r"erg[aä]nz\w*|hinzuf(?:ue|ü|u|a|ä)g\w*|f(?:ue|ü|u|a|ä)ge\s+.{0,60}?\bhinzu\b|verschieb\w*|umbenenn\w*|rename\w*|"
    r"lösch\w*|loesch\w*|entfern\w*|lies\b|lese\w*|lesen\b|zeig\w*|anzeigen|auflisten|"
    r"liste\s+.{0,40}?\bauf\b|fuehre\w*|führe\w*|ausfuehren|ausführen|starte\w*|"
    r"run|execute|create\w*|write\w*|make\b|build\w*|generate\w*|save\b|delete\w*|remove\w*|"
    r"edit\w*|change\w*|replace\w*|read\b|list\b|show\b"
    r")(?![\wäöüß])",
    re.DOTALL,
)


def requests_tool_action(text: str) -> bool:
    """True when the user clearly asks for a file/folder/command action."""
    if not isinstance(text, str):
        return False
    normalized = text.strip().casefold()
    if not normalized:
        return False
    if _QUESTION_START_RE.match(normalized):
        return False
    return bool(_ACTION_RE.search(normalized))


def last_user_text(messages: Sequence[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return message.content or ""
    return ""


def parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid tool call JSON object from model output."""
    if not isinstance(text, str):
        return None
    candidate = text.strip()
    if not candidate:
        return None
    if "<tool_call>" in candidate:
        candidate = candidate.split("<tool_call>", 1)[1]
        candidate = candidate.split("</tool_call>", 1)[0].strip()
    elif candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()
    start = candidate.find("{")
    if start == -1:
        return None
    try:
        obj, _end = json.JSONDecoder().raw_decode(candidate[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool")
    arguments = obj.get("arguments", obj.get("args", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if isinstance(arguments, dict):
        arguments = {key: (value.strip() if isinstance(value, str) else value) for key, value in arguments.items()}
    if not isinstance(name, str) or name not in TOOL_NAMES:
        return None
    if not isinstance(arguments, dict):
        return None
    return {"name": name, "arguments": arguments}


def summarize_tool_arguments(name: str, arguments: Dict[str, Any]) -> str:
    if name in ("read_file", "delete_file", "list_files"):
        return str(arguments.get("path", "."))
    if name == "write_file":
        content = str(arguments.get("content", ""))
        return f"{arguments.get('path', '')} ({len(content)} Zeichen)"
    if name == "replace_in_file":
        return f"{arguments.get('path', '')} (ersetze {len(str(arguments.get('old', '')))} Zeichen)"
    if name == COMMAND_TOOL:
        command = str(arguments.get("command", arguments.get("cmd", "")))
        if len(command) > 200:
            command = command[:200] + " ..."
        return command
    return str(arguments)


class LlamaEngine:
    def __init__(
        self,
        project_root: str | Path,
        config: Optional[Dict[str, Any]] = None,
        workspace_dir: Optional[str | Path] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.config_path = self.project_root / "config" / "engine.json"
        if config is None:
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.config: Dict[str, Any] = dict(config)
        self.host = str(self.config.get("host", "127.0.0.1"))
        self.port = int(self.config.get("port", 8090))
        self.base_url = f"http://{self.host}:{self.port}"
        self.context_size = int(self.config.get("context_size", 4096))
        self.model_path = (self.project_root / self.config["model"]).resolve()
        mmproj = self.config.get("mmproj")
        self.mmproj_path = (self.project_root / mmproj).resolve() if mmproj else None
        self.server_path = (self.project_root / self.config["llama_server"]).resolve()
        self.log_path = (self.project_root / self.config.get("log", "data/logs/llama-server.log")).resolve()
        configured_workspace = workspace_dir if workspace_dir is not None else self.config.get("workspace", "workspace")
        self.workspace = Workspace(self.project_root / configured_workspace)
        self.default_workspace = self.workspace.root
        self.approvals = ApprovalRegistry()
        self.workspace_rel = self._workspace_label(self.workspace.root)

        self._lock = threading.RLock()
        self._start_lock = threading.Lock()
        self._wait_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._state = "stopped"
        self._error: Optional[str] = None
        self._started_at: Optional[float] = None
        self._log_handle = None

    # ----------------------------------------------------------------- status
    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._state == "ready"

    @property
    def is_loaded(self) -> bool:
        return self.is_ready

    def status(self) -> Dict[str, Any]:
        with self._lock:
            state = self._state
            error = self._error
        model_rel = self.model_path.relative_to(self.project_root).as_posix() if self.model_path.is_relative_to(self.project_root) else str(self.model_path)
        return {
            "loaded": state == "ready",
            "state": state,
            "engine": "llama.cpp (Vulkan)",
            "checkpoint": model_rel,
            "model_name": self.config.get("model_name", self.model_path.name),
            "step": None,
            "val_loss": None,
            "device": "Vulkan GPU / CPU",
            "gpu_name": "NVIDIA GeForce GTX 1050 Ti",
            "params": None,
            "vocab_size": None,
            "max_seq_len": self.context_size,
            "n_layers": None,
            "d_model": None,
            "cuda_available": True,
            "default_checkpoint": model_rel,
            "workspace": self.workspace_rel,
            "port": self.port,
            "error": error,
        }

    # ------------------------------------------------------------- settings
    @staticmethod
    def _layers_for_vram_budget(vram_budget_gb: float) -> int:
        layers = int(round((vram_budget_gb - VRAM_BASE_GB) / VRAM_PER_LAYER_GB))
        return max(0, min(MAX_GPU_LAYERS, layers))

    @staticmethod
    def _vram_budget_for_layers(gpu_layers: int) -> float:
        return min(VRAM_TOTAL_GB, VRAM_BASE_GB + VRAM_PER_LAYER_GB * max(0, gpu_layers))

    def settings(self) -> Dict[str, Any]:
        with self._lock:
            gpu_layers = max(0, min(MAX_GPU_LAYERS, int(self.config.get("gpu_layers", MAX_GPU_LAYERS))))
            context_size = max(MIN_CONTEXT_SIZE, min(MAX_CONTEXT_SIZE, int(self.context_size)))
            threads = int(self.config.get("threads", 6))
            vram_budget = float(self.config.get("vram_budget_gb") or 0.0)
            if vram_budget <= 0.0:
                vram_budget = self._vram_budget_for_layers(gpu_layers)
            ram_budget = float(self.config.get("ram_budget_gb") or 0.0)
            if ram_budget <= 0.0:
                ram_budget = context_size / 1024.0
            state = self._state
        return {
            "gpu_layers": gpu_layers,
            "max_gpu_layers": MAX_GPU_LAYERS,
            "context_size": context_size,
            "min_context_size": MIN_CONTEXT_SIZE,
            "max_context_size": MAX_CONTEXT_SIZE,
            "threads": threads,
            "vram_total_gb": VRAM_TOTAL_GB,
            "vram_budget_gb": round(vram_budget, 2),
            "vram_estimate_gb": round(self._vram_budget_for_layers(gpu_layers), 2),
            "ram_total_gb": round(total_ram_gb(), 1),
            "ram_budget_gb": round(ram_budget, 2),
            "ram_min_gb": 0.5,
            "ram_max_gb": 8.0,
            "flash_attention": bool(self.config.get("flash_attention", True)),
            "state": state,
        }

    def _persist_config(self) -> None:
        if not self.config_path.is_file():
            return
        data = json.loads(self.config_path.read_text(encoding="utf-8"))
        for key in (
            "gpu_layers",
            "context_size",
            "threads",
            "vram_budget_gb",
            "ram_budget_gb",
            "flash_attention",
        ):
            if key in self.config:
                data[key] = self.config[key]
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.config_path)

    def update_settings(
        self,
        *,
        vram_budget_gb: Optional[float] = None,
        ram_budget_gb: Optional[float] = None,
        gpu_layers: Optional[int] = None,
        context_size: Optional[int] = None,
        threads: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            old = {
                "gpu_layers": int(self.config.get("gpu_layers", MAX_GPU_LAYERS)),
                "context_size": int(self.context_size),
                "threads": int(self.config.get("threads", 6)),
                "vram_budget_gb": float(self.settings()["vram_budget_gb"]),
                "ram_budget_gb": float(self.settings()["ram_budget_gb"]),
                "flash_attention": bool(self.config.get("flash_attention", True)),
            }
            new = dict(old)

            if vram_budget_gb is not None:
                try:
                    budget = float(vram_budget_gb)
                except (TypeError, ValueError) as exc:
                    raise ValueError("VRAM-Budget ist keine gueltige Zahl.") from exc
                if not (0.5 <= budget <= 16.0):
                    raise ValueError("VRAM-Budget muss zwischen 0,5 und 16 GB liegen.")
                new["vram_budget_gb"] = budget
                new["gpu_layers"] = self._layers_for_vram_budget(budget)
            elif gpu_layers is not None:
                try:
                    layers = int(gpu_layers)
                except (TypeError, ValueError) as exc:
                    raise ValueError("GPU-Layer ist keine gueltige Zahl.") from exc
                if layers < 0 or layers > MAX_GPU_LAYERS:
                    raise ValueError(f"GPU-Layer muessen zwischen 0 und {MAX_GPU_LAYERS} liegen.")
                new["gpu_layers"] = layers
                new["vram_budget_gb"] = round(self._vram_budget_for_layers(layers), 2)

            if ram_budget_gb is not None:
                try:
                    budget = float(ram_budget_gb)
                except (TypeError, ValueError) as exc:
                    raise ValueError("RAM-Budget ist keine gueltige Zahl.") from exc
                if not (0.5 <= budget <= 8.0):
                    raise ValueError("RAM-Budget muss zwischen 0,5 und 8,0 GB liegen.")
                new["ram_budget_gb"] = budget
                new["context_size"] = max(MIN_CONTEXT_SIZE, min(MAX_CONTEXT_SIZE, int(round(budget * 1024))))
            elif context_size is not None:
                try:
                    ctx = int(context_size)
                except (TypeError, ValueError) as exc:
                    raise ValueError("Kontextgroesse ist keine gueltige Zahl.") from exc
                if ctx < MIN_CONTEXT_SIZE or ctx > MAX_CONTEXT_SIZE:
                    raise ValueError(f"Kontextgroesse muss zwischen {MIN_CONTEXT_SIZE} und {MAX_CONTEXT_SIZE} Tokens liegen.")
                new["context_size"] = ctx
                new["ram_budget_gb"] = round(ctx / 1024.0, 2)

            if threads is not None:
                try:
                    count = int(threads)
                except (TypeError, ValueError) as exc:
                    raise ValueError("Thread-Anzahl ist keine gueltige Zahl.") from exc
                if count < 1 or count > 16:
                    raise ValueError("Thread-Anzahl muss zwischen 1 und 16 liegen.")
                new["threads"] = count

            if new == old:
                return {"restarted": False, "rolled_back": False, "settings": self.settings(), "status": self.status()}

            proc = self._proc
            was_running = proc is not None and proc.poll() is None
            self.config.update(new)
            self.context_size = new["context_size"]
            self._persist_config()

        if not was_running:
            with self._lock:
                return {"restarted": False, "rolled_back": False, "settings": self.settings(), "status": self.status()}

        self.stop()
        status = self.start(wait=True)
        if status.get("state") == "error":
            error = status.get("error") or "Engine-Neustart fehlgeschlagen"
            with self._lock:
                self.config.update(old)
                self.context_size = old["context_size"]
                self._persist_config()
            self.stop()
            rollback_status = self.start(wait=True)
            return {
                "restarted": True,
                "rolled_back": True,
                "error": f"{error} (vorherige Einstellungen wiederhergestellt)",
                "settings": self.settings(),
                "status": rollback_status,
            }
        return {"restarted": True, "rolled_back": False, "settings": self.settings(), "status": status}

    # ------------------------------------------------------------- lifecycle
    def _log_tail(self, max_chars: int = 1200) -> str:
        try:
            data = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return data[-max_chars:].strip()

    def _command(self) -> List[str]:
        cmd = [
            str(self.server_path),
            "-m", str(self.model_path),
        ]
        if self.mmproj_path is not None and self.mmproj_path.is_file():
            cmd += ["--mmproj", str(self.mmproj_path)]
        cmd += [
            "-c", str(self.context_size),
            "--parallel", str(int(self.config.get("parallel", 1))),
            "-ngl", str(int(self.config.get("gpu_layers", 36))),
            "-t", str(int(self.config.get("threads", 6))),
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--host", self.host,
            "--port", str(self.port),
            "--jinja",
        ]
        if self.config.get("flash_attention", True):
            cmd += ["-fa", "on"]
        if self.config.get("image_min_tokens"):
            cmd += ["--image-min-tokens", str(int(self.config["image_min_tokens"]))]
        return cmd

    def _spawn_locked(self) -> None:
        if not self.server_path.is_file():
            raise RuntimeError(f"llama-server nicht gefunden: {self.server_path}")
        if not self.model_path.is_file():
            raise RuntimeError(f"Modell nicht gefunden: {self.model_path}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = open(self.log_path, "ab", buffering=0)
        creationflags = 0
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW
        self._proc = subprocess.Popen(
            self._command(),
            cwd=str(self.project_root),
            stdin=subprocess.DEVNULL,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        self._state = "starting"
        self._error = None
        self._started_at = time.time()

    def _server_responding(self, timeout: float = 0.4) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/health", timeout=timeout)
            return resp.status_code == 200
        except (httpx.HTTPError, ValueError):
            return False

    def start(self, wait: bool = True) -> Dict[str, Any]:
        with self._lock:
            if self._state == "ready" and self._proc is not None and self._proc.poll() is None:
                return self.status()
        with self._start_lock:
            with self._lock:
                alive = self._proc is not None and self._proc.poll() is None
                if not alive:
                    self._close_log_locked()
                    if self._server_responding():
                        self._state = "error"
                        self._error = (
                            f"Port {self.port} ist bereits belegt (vermutlich laeuft noch ein llama-server). "
                            "Bitte den Prozess beenden oder den Port in config/engine.json aendern."
                        )
                        return self.status()
                    self._state = "starting"
                    self._error = None
                    try:
                        self._spawn_locked()
                    except Exception as exc:  # noqa: BLE001
                        self._state = "error"
                        self._error = str(exc)
                        self._close_log_locked()
                        return self.status()
            if wait:
                self._wait_ready()
            else:
                threading.Thread(target=self._wait_ready, daemon=True).start()
        return self.status()

    def _close_log_locked(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    def _wait_ready(self) -> None:
        with self._wait_lock:
            timeout = float(self.config.get("startup_timeout_seconds", 120))
            deadline = time.time() + timeout
            while True:
                with self._lock:
                    proc = self._proc
                    if self._state == "ready":
                        return
                if proc is None:
                    return
                code = proc.poll()
                if code is not None:
                    with self._lock:
                        self._state = "error"
                        self._error = f"llama-server beendet (Code {code}). {self._log_tail(600)}"
                    return
                try:
                    resp = httpx.get(f"{self.base_url}/health", timeout=1.0)
                    if resp.status_code == 200 and resp.json().get("status") == "ok":
                        if proc.poll() is not None:
                            continue
                        with self._lock:
                            self._state = "ready"
                            self._error = None
                        return
                except (httpx.HTTPError, ValueError):
                    pass
                if time.time() > deadline:
                    self.stop()
                    with self._lock:
                        self._state = "error"
                        self._error = f"llama-server startet nicht innerhalb von {int(timeout)} s. {self._log_tail(600)}"
                    return
                time.sleep(0.3)

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._state = "stopped"
            self._error = None
            self._close_log_locked()
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        return self.status()

    def load(self, _checkpoint: Optional[str] = None) -> Dict[str, Any]:
        return self.start(wait=True)

    def unload(self) -> Dict[str, Any]:
        return self.stop()

    def try_load_default(self) -> bool:
        status = self.start(wait=False)
        return status.get("state") in ("starting", "ready")

    def ensure_ready(self, timeout: Optional[float] = None) -> None:
        with self._lock:
            state = self._state
            proc = self._proc
            error = self._error
        if state == "ready" and proc is not None and proc.poll() is None:
            return
        if state == "starting" and proc is not None and proc.poll() is None:
            deadline = time.time() + float(timeout or self.config.get("startup_timeout_seconds", 120))
            while time.time() < deadline:
                with self._lock:
                    if self._state == "ready":
                        return
                    if self._state == "error":
                        raise RuntimeError(self._error or "Modellstart fehlgeschlagen.")
                time.sleep(0.3)
            raise RuntimeError("Modell startet noch nicht. Bitte kurz warten.")
        self.start(wait=True)
        with self._lock:
            if self._state != "ready":
                raise RuntimeError(self._error or "Modell konnte nicht gestartet werden.")

    # -------------------------------------------------------------- messages
    def _workspace_label(self, root: Path) -> str:
        try:
            return root.relative_to(self.project_root).as_posix()
        except ValueError:
            return root.as_posix()

    def set_workspace(self, folder: Optional[str]) -> str:
        current = self.workspace.root
        if not folder or not str(folder).strip():
            candidate = self.default_workspace
        else:
            raw = Path(str(folder).strip())
            candidate = raw if raw.is_absolute() else (current / raw)
            candidate = candidate.resolve()
        if not candidate.is_dir():
            raise WorkspaceError(f"Ordner nicht gefunden: {folder}")
        self.workspace = Workspace(candidate)
        self.config["workspace"] = str(self.workspace.root)
        self.workspace_rel = self._workspace_label(self.workspace.root)
        return self.workspace_rel

    def _system_prompt(self) -> str:
        return TOOL_PROTOCOL.replace("`workspace`", f"`{self.workspace_rel}`") + (
            f"\nAktueller Arbeitsordner: {self.workspace.root} (angezeigt als {self.workspace_rel}). "
            "Pfade sind relativ zu diesem Ordner; der Nutzer kann den Ordner im UI wechseln. "
            "Beispiel: Datei `notizen/einkauf.txt` liegt unter <Arbeitsordner>/notizen/einkauf.txt und wird als path \"notizen/einkauf.txt\" angesprochen."
        )

    def _prepare_messages(self, messages: Sequence[ChatMessage], images: Sequence[str]) -> List[Dict[str, Any]]:
        system_parts = [self._system_prompt()]
        extra_systems = [m.content.strip() for m in messages if m.role == "system" and m.content.strip()]
        if extra_systems:
            system_parts.append("\n".join(extra_systems))
        prepared: List[Dict[str, Any]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
        dialogue = [m for m in messages if m.role != "system"]
        last_index = len(dialogue) - 1
        for idx, message in enumerate(dialogue):
            content = message.content.strip()
            if not content:
                continue
            if message.role == "user" and idx == last_index and images:
                parts: List[Dict[str, Any]] = [{"type": "text", "text": content}]
                for url in images:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                prepared.append({"role": "user", "content": parts})
            else:
                prepared.append({"role": message.role, "content": content})
        if len(prepared) == 1:
            prepared.append({"role": "user", "content": "Hallo"})

        def content_chars(message: Dict[str, Any]) -> int:
            content = message.get("content", "")
            if isinstance(content, str):
                return len(content)
            return sum(len(part.get("text", "")) if part.get("type") == "text" else 0 for part in content)

        limit = max(10_000, int(self.context_size * 2.5))
        while len(prepared) > 2:
            total = sum(content_chars(m) for m in prepared)
            if total <= limit:
                break
            prepared.pop(1)
        return prepared

    def _completion_max_tokens(self, prepared: Sequence[Dict[str, Any]], request: ChatRequest) -> int:
        wanted = max(int(request.max_new_tokens), TOOL_MIN_MAX_TOKENS)
        prompt_tokens = 64
        for message in prepared:
            content = message.get("content", "")
            if isinstance(content, str):
                prompt_tokens += int(len(content) / 3.2) + 8
            else:
                for part in content:
                    if part.get("type") == "text":
                        prompt_tokens += int(len(part.get("text", "")) / 3.2) + 8
                    else:
                        prompt_tokens += 1200
        available = self.context_size - prompt_tokens - 64
        return max(256, min(wanted, available))

    # -------------------------------------------------------------- streaming
    def _stream_completion(self, payload: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        timeout = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload) as response:
                if response.status_code != 200:
                    body = response.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"llama-server Fehler {response.status_code}: {body[:400]}")
                for line in response.iter_lines():
                    if not line:
                        continue
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    yield chunk

    def _tool_result_message(self, name: str, result: str, denied: bool = False) -> Dict[str, str]:
        if denied:
            hint = "Der Nutzer hat diesen Tool-Aufruf abgelehnt. Fuehre ihn nicht aus und beantworte die urspruengliche Anfrage direkt ohne weitere Tools."
        else:
            hint = "Verarbeite das Tool-Ergebnis. Antworte jetzt kurz auf Deutsch oder rufe, falls noetig, ein weiteres Tool auf."
        return {
            "role": "user",
            "content": f"TOOL_RESULT ({name}):\n{result}\n\n{hint}",
        }

    def chat_events(
        self,
        messages: Sequence[ChatMessage],
        request: ChatRequest,
        images: Optional[Sequence[str]] = None,
        workspace: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        self.ensure_ready()
        if workspace is not None:
            try:
                self.set_workspace(workspace or None)
            except WorkspaceError:
                self.set_workspace(None)
        prepared = self._prepare_messages(messages, images or [])
        started = time.perf_counter()
        prompt_tokens = 0
        completion_tokens = 0
        total_text = ""
        last_finish = "stop"
        tools_used: List[str] = []
        tool_seq = 0
        force_tool = requests_tool_action(last_user_text(messages))
        corrections = 0

        for _round in range(5):
            payload: Dict[str, Any] = {
                "model": "local",
                "messages": prepared,
                "max_tokens": self._completion_max_tokens(prepared, request),
                "temperature": min(float(request.temperature), 0.25) if force_tool else float(request.temperature),
                "top_p": float(request.top_p),
                "stream": True,
                "stream_options": {"include_usage": True},
                "tools": NATIVE_TOOLS,
                "tool_choice": "required" if force_tool else "auto",
            }
            if request.top_k:
                payload["top_k"] = int(request.top_k)
            if request.repetition_penalty and request.repetition_penalty != 1.0:
                payload["repeat_penalty"] = float(request.repetition_penalty)
            if request.seed is not None:
                payload["seed"] = int(request.seed)

            buffer = ""
            mode = "detect"
            round_text = ""
            tool_call: Optional[Dict[str, Any]] = None
            round_finish = "stop"
            native_calls: Dict[int, Dict[str, Any]] = {}
            deferred: List[str] = []

            for chunk in self._stream_completion(payload):
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = max(prompt_tokens, int(usage.get("prompt_tokens") or 0))
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    round_finish = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                for native in delta.get("tool_calls") or []:
                    if not isinstance(native, dict):
                        continue
                    try:
                        index = int(native.get("index", 0))
                    except (TypeError, ValueError):
                        index = 0
                    entry = native_calls.setdefault(index, {"name": "", "arguments": ""})
                    function = native.get("function") or {}
                    name_part = function.get("name")
                    if isinstance(name_part, str) and name_part:
                        entry["name"] = name_part
                    arguments_part = function.get("arguments")
                    if isinstance(arguments_part, str):
                        entry["arguments"] += arguments_part
                    elif isinstance(arguments_part, dict):
                        entry["arguments"] += json.dumps(arguments_part, ensure_ascii=False)
                piece = delta.get("content") or ""
                if not piece:
                    continue
                round_text += piece
                buffer += piece

                tag_index = buffer.find(TOOL_TAG)
                if tag_index != -1:
                    before = buffer[:tag_index]
                    if before:
                        if force_tool:
                            deferred.append(before)
                        else:
                            total_text += before
                            yield {"type": "token", "text": before}
                    buffer = buffer[tag_index:]
                    mode = "hold"
                    parsed = parse_tool_call(buffer)
                    if parsed is not None:
                        tool_call = parsed
                        mode = "tool"
                        break
                    continue

                if mode in ("detect", "hold") and not buffer.lstrip():
                    continue
                stripped = buffer.lstrip()
                if mode == "hold" or (mode == "detect" and stripped.startswith("{")):
                    mode = "hold"
                    parsed = parse_tool_call(buffer)
                    if parsed is not None:
                        tool_call = parsed
                        mode = "tool"
                        break
                    continue

                hold_len = 0
                for k in range(min(len(TOOL_TAG) - 1, len(buffer)), 0, -1):
                    if TOOL_TAG.startswith(buffer[-k:]):
                        hold_len = k
                        break
                emit_len = len(buffer) - hold_len
                if emit_len > 0:
                    out = buffer[:emit_len]
                    buffer = buffer[emit_len:]
                    if force_tool:
                        deferred.append(out)
                    else:
                        total_text += out
                        yield {"type": "token", "text": out}
                if mode == "detect":
                    mode = "stream"

            if tool_call is None and native_calls:
                for index in sorted(native_calls):
                    raw_call = native_calls[index]
                    name = str(raw_call.get("name") or "")
                    if name not in TOOL_NAMES:
                        continue
                    raw_arguments = str(raw_call.get("arguments") or "").strip()
                    try:
                        arguments = json.loads(raw_arguments) if raw_arguments else {}
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(arguments, dict):
                        continue
                    tool_call = {"name": name, "arguments": arguments}
                    break

            last_finish = round_finish
            truncated = False
            if tool_call is None:
                if mode == "hold":
                    parsed = parse_tool_call(round_text)
                    if parsed is not None:
                        tool_call = parsed
                        mode = "tool"
                    else:
                        stripped = round_text.lstrip()
                        tag_started = stripped.startswith(TOOL_TAG)
                        looks_like_tool_json = tag_started or (
                            stripped.startswith("{")
                            and '"name"' in stripped
                            and any(name in stripped for name in TOOL_NAMES)
                        )
                        if looks_like_tool_json:
                            notice = (
                                "FEHLER: Der Tool-Aufruf war unvollstaendig oder zu lang "
                                "(Token-Limit) und wurde nicht ausgefuehrt. Bitte erneut versuchen "
                                "oder eine kuerzere Datei anfordern."
                            )
                            deferred.clear()
                            total_text += notice
                            yield {"type": "token", "text": notice}
                            last_finish = "tool_truncated"
                        elif buffer:
                            if force_tool:
                                deferred.append(buffer)
                            else:
                                total_text += buffer
                                yield {"type": "token", "text": buffer}
                elif mode == "detect" and round_text.strip():
                    if force_tool:
                        deferred.append(round_text)
                    else:
                        total_text += round_text
                        yield {"type": "token", "text": round_text}
                elif buffer:
                    if force_tool:
                        deferred.append(buffer)
                    else:
                        total_text += buffer
                        yield {"type": "token", "text": buffer}

            if tool_call is None:
                if truncated:
                    break
                if force_tool and corrections < 2:
                    corrections += 1
                    if round_text.strip():
                        prepared.append({"role": "assistant", "content": round_text.strip()})
                    prepared.append(
                        {
                            "role": "user",
                            "content": (
                                "Du hast kein Tool aufgerufen, obwohl der Nutzer eine Datei-, Ordner- oder "
                                "Kommandoaktion verlangt. Rufe JETZT das passende Tool auf und gib nur den "
                                "Tool-Aufruf aus."
                            ),
                        }
                    )
                    deferred.clear()
                    last_finish = "tool_retry"
                    continue
                if deferred:
                    pending = "".join(deferred)
                    deferred.clear()
                    total_text += pending
                    yield {"type": "token", "text": pending}
                break

            if deferred:
                pending = "".join(deferred)
                deferred.clear()
                total_text += pending
                yield {"type": "token", "text": pending}
            force_tool = False

            name = tool_call["name"]
            arguments = tool_call["arguments"]
            tool_seq += 1
            call_id = f"tool-{tool_seq}"
            tools_used.append(name)
            round_text = round_text.strip()
            prepared.append({"role": "assistant", "content": round_text or json.dumps(tool_call, ensure_ascii=False)})
            yield {
                "type": "tool",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
                "summary": summarize_tool_arguments(name, arguments),
                "status": "started",
            }

            denied = False
            approved = True
            change: Optional[Dict[str, Any]] = None
            if name in APPROVAL_TOOLS:
                approval_id = self.approvals.create(name, arguments)
                yield {
                    "type": "approval_request",
                    "id": approval_id,
                    "call_id": call_id,
                    "tool": name,
                    "arguments": arguments,
                    "summary": summarize_tool_arguments(name, arguments),
                }
                decision = self.approvals.wait(approval_id)
                if decision is None:
                    approved = False
                    denied = True
                    result = "FEHLER: Zeitueberschreitung bei der Bestaetigung. Der Tool-Aufruf wurde nicht ausgefuehrt."
                elif not decision:
                    approved = False
                    denied = True
                    result = "Der Nutzer hat den Tool-Aufruf abgelehnt."
                else:
                    result = ""
            if approved:
                try:
                    result = self.workspace.execute(name, arguments)
                    if not str(result).startswith("FEHLER"):
                        change = self.workspace.last_change
                except WorkspaceError as exc:
                    result = f"FEHLER: {exc}"
                except Exception as exc:  # noqa: BLE001
                    result = f"FEHLER: {exc}"

            success = not denied and not str(result).startswith("FEHLER")
            yield {
                "type": "tool",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
                "summary": summarize_tool_arguments(name, arguments),
                "status": "denied" if denied else ("done" if success else "error"),
                "result": str(result)[:800],
                "change": change,
            }
            prepared.append(self._tool_result_message(name, result, denied=denied))
            last_finish = "tool_calls"
        else:
            last_finish = "tool_calls"

        elapsed = max(time.perf_counter() - started, 1e-6)
        yield {
            "type": "done",
            "text": total_text,
            "finish_reason": last_finish,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_second": round(completion_tokens / elapsed, 1) if completion_tokens else 0.0,
            "tools": tools_used,
        }
