"""Sandboxed file operations inside the SWIFFERS workspace folder."""

from __future__ import annotations

import difflib
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 1_000_000
MAX_LIST_ENTRIES = 200
MAX_LINES = 500
MAX_DIFF_ROWS = 300
MAX_DIFF_LINE_CHARS = 2000
DIFF_CONTEXT_LINES = 3
MAX_COMMAND_LINES = 200
MAX_COMMAND_CHARS = 4000

READ_TOOLS = {"list_files", "read_file"}
WRITE_TOOLS = {"write_file", "replace_in_file", "delete_file"}
COMMAND_TOOL = "run_command"
TOOL_NAMES = READ_TOOLS | WRITE_TOOLS | {COMMAND_TOOL}


class WorkspaceError(ValueError):
    """Raised when a tool call is invalid or unsafe."""


class Workspace:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.last_change: Optional[Dict[str, Any]] = None

    def resolve(self, relative: str) -> Path:
        if not isinstance(relative, str) or not relative.strip():
            raise WorkspaceError("Pfad muss eine nicht-leere Zeichenkette sein.")
        text = relative.strip()
        if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
            text = text[1:-1].strip()
        if not text:
            raise WorkspaceError("Pfad muss eine nicht-leere Zeichenkette sein.")
        raw = Path(text)
        if raw.is_absolute():
            candidate = raw.resolve()
            if not candidate.is_relative_to(self.root):
                raise WorkspaceError("Absoluter Pfad liegt ausserhalb des Workspace.")
            return candidate
        if ".." in raw.parts:
            raise WorkspaceError("Pfad darf kein '..' enthalten.")
        parts = list(raw.parts)
        if parts and parts[0].lower() == self.root.name.lower():
            parts = parts[1:]
        candidate = (self.root.joinpath(*parts) if parts else self.root).resolve()
        if not candidate.is_relative_to(self.root):
            raise WorkspaceError("Pfad verlaesst den Workspace.")
        return candidate

    def _display(self, path: Path) -> str:
        rel = path.relative_to(self.root).as_posix()
        return rel if rel != "." else "."

    def _read_text_for_diff(self, path: Path) -> Optional[str]:
        try:
            if not path.is_file() or path.stat().st_size > MAX_READ_BYTES:
                return None
            data = path.read_bytes()
        except OSError:
            return None
        if b"\x00" in data:
            return None
        return data.decode("utf-8", errors="replace")

    def _atomic_write(self, file_path: Path, encoded: bytes) -> None:
        tmp_path = file_path.with_name(f".{file_path.name}.tmp-{uuid.uuid4().hex[:12]}")
        try:
            tmp_path.write_bytes(encoded)
            os.replace(tmp_path, file_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    @staticmethod
    def _diff_rows(old_text: str, new_text: str) -> Tuple[List[Dict[str, Any]], int, int, bool]:
        old_lines = old_text.splitlines()
        new_lines = new_text.splitlines()
        matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        raw: List[Tuple[str, Optional[int], Optional[int], str]] = []
        added = 0
        removed = 0
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                block = old_lines[i1:i2]
                if len(block) > DIFF_CONTEXT_LINES * 2:
                    for k in range(DIFF_CONTEXT_LINES):
                        raw.append(("ctx", i1 + k + 1, j1 + k + 1, block[k]))
                    hidden = len(block) - DIFF_CONTEXT_LINES * 2
                    raw.append(("gap", None, None, f"... {hidden} unveraenderte Zeile(n)"))
                    for k in range(len(block) - DIFF_CONTEXT_LINES, len(block)):
                        raw.append(("ctx", i1 + k + 1, j1 + k + 1, block[k]))
                else:
                    for k, line in enumerate(block):
                        raw.append(("ctx", i1 + k + 1, j1 + k + 1, line))
            elif tag in ("replace", "delete"):
                for k in range(i1, i2):
                    raw.append(("del", k + 1, None, old_lines[k]))
                    removed += 1
                if tag == "replace":
                    for k in range(j1, j2):
                        raw.append(("add", None, k + 1, new_lines[k]))
                        added += 1
            elif tag == "insert":
                for k in range(j1, j2):
                    raw.append(("add", None, k + 1, new_lines[k]))
                    added += 1
        truncated = len(raw) > MAX_DIFF_ROWS
        if truncated:
            omitted = len(raw) - MAX_DIFF_ROWS
            raw = raw[:MAX_DIFF_ROWS]
            raw.append(("gap", None, None, f"... {omitted} weitere Diff-Zeile(n) ausgeblendet"))
        rows: List[Dict[str, Any]] = []
        for kind, old_no, new_no, text in raw:
            if kind == "gap":
                rows.append({"t": "gap", "old": None, "new": None, "text": text})
                continue
            clipped = text if len(text) <= MAX_DIFF_LINE_CHARS else text[:MAX_DIFF_LINE_CHARS] + " ..."
            rows.append({"t": kind, "old": old_no, "new": new_no, "text": clipped})
        return rows, added, removed, truncated

    def _make_change(
        self,
        path: Path,
        action: str,
        summary: str,
        old_text: Optional[str],
        new_text: Optional[str],
    ) -> Dict[str, Any]:
        rows, added, removed, truncated = self._diff_rows(old_text or "", new_text or "")
        return {
            "path": self._display(path),
            "action": action,
            "summary": summary,
            "added": added,
            "removed": removed,
            "diff": rows,
            "truncated": truncated,
        }

    def list_tree(self, path: str = ".", max_depth: int = 4) -> Dict[str, Any]:
        base = self.resolve(path)
        if not base.exists() or not base.is_dir():
            raise WorkspaceError(f"Ordner nicht gefunden: {path}")
        depth_limit = max(1, min(int(max_depth or 4), 6))
        base_depth = len(base.relative_to(self.root).parts)
        entries: List[Dict[str, Any]] = []
        truncated = False

        def walk(current: Path) -> None:
            nonlocal truncated
            try:
                children = sorted(
                    (child for child in current.iterdir() if not child.is_symlink()),
                    key=lambda item: (not item.is_dir(), item.name.lower()),
                )
            except OSError:
                return
            for child in children:
                if len(entries) >= MAX_LIST_ENTRIES:
                    truncated = True
                    return
                depth = len(child.relative_to(self.root).parts) - base_depth - 1
                rel = self._display(child)
                if child.is_dir():
                    entries.append({"type": "dir", "name": child.name, "path": rel, "depth": depth})
                    if len(entries) - 1 < MAX_LIST_ENTRIES and len(child.relative_to(self.root).parts) - base_depth < depth_limit:
                        walk(child)
                        if truncated:
                            return
                elif child.is_file():
                    try:
                        size = child.stat().st_size
                    except OSError:
                        size = 0
                    entries.append({"type": "file", "name": child.name, "path": rel, "depth": depth, "size": size})

        walk(base)
        return {"root": self._display(base), "entries": entries, "truncated": truncated}

    def preview_file(self, path: str, max_bytes: int = 50_000) -> Dict[str, Any]:
        file_path = self.resolve(path)
        if not file_path.is_file():
            raise WorkspaceError(f"Datei nicht gefunden: {path}")
        size = file_path.stat().st_size
        limit = max(1000, min(int(max_bytes or 50_000), MAX_READ_BYTES))
        with file_path.open("rb") as handle:
            data = handle.read(limit + 1)
        if b"\x00" in data:
            raise WorkspaceError("Binaerdatei kann nicht als Text angezeigt werden.")
        truncated = len(data) > limit
        content = data[:limit].decode("utf-8", errors="replace")
        return {
            "path": self._display(file_path),
            "size": size,
            "truncated": truncated,
            "content": content,
        }

    def list_files(self, path: str = ".", max_depth: int = 3) -> str:
        base = self.resolve(path)
        if not base.exists():
            return f"FEHLER: Pfad existiert nicht: {path}"
        if not base.is_dir():
            return f"FEHLER: Kein Ordner: {path}"
        depth_limit = max(1, min(int(max_depth or 3), 6))
        base_depth = len(base.relative_to(self.root).parts)
        entries: List[str] = []
        for current, dirnames, filenames in os.walk(base):
            current_path = Path(current)
            depth = len(current_path.relative_to(self.root).parts) - base_depth
            dirnames[:] = sorted(
                d for d in dirnames
                if not (current_path / d).is_symlink() and depth < depth_limit - 1
            )
            for name in sorted(filenames):
                file_path = current_path / name
                if file_path.is_symlink():
                    continue
                rel = self._display(file_path)
                size = file_path.stat().st_size
                entries.append(f"{rel} ({size} Bytes)")
                if len(entries) >= MAX_LIST_ENTRIES:
                    entries.append("... (Liste gekuerzt)")
                    return "\n".join(entries)
            if depth < depth_limit - 1:
                for name in dirnames:
                    dir_path = current_path / name
                    entries.append(f"{self._display(dir_path)}/")
                    if len(entries) >= MAX_LIST_ENTRIES:
                        entries.append("... (Liste gekuerzt)")
                        return "\n".join(entries)
        return "\n".join(entries) if entries else "(leer)"

    def read_file(self, path: str, start_line: int = 1, max_lines: int = 400) -> str:
        file_path = self.resolve(path)
        if not file_path.is_file():
            return f"FEHLER: Datei nicht gefunden: {path}"
        with file_path.open("rb") as handle:
            data = handle.read(MAX_READ_BYTES + 1)
        if b"\x00" in data:
            return f"FEHLER: Binaerdatei kann nicht als Text gelesen werden: {self._display(file_path)}"
        truncated_bytes = len(data) > MAX_READ_BYTES
        text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(start_line or 1))
        limit = max(1, min(int(max_lines or 400), MAX_LINES))
        chunk = lines[start - 1 : start - 1 + limit]
        numbered = "\n".join(f"{start + i}: {line}" for i, line in enumerate(chunk))
        if chunk:
            footer = f"\n[Datei: {self._display(file_path)} | Zeilen {start}-{start + len(chunk) - 1} von {total}"
        else:
            footer = f"\n[Datei: {self._display(file_path)} | keine Zeilen im Bereich {start}-{start + limit - 1} (Datei hat {total} Zeilen)"
        if truncated_bytes:
            footer += " | gekuerzt (Datei groesser als 200 KB)"
        footer += "]"
        return (numbered if numbered else "(leer)") + footer

    def write_file(self, path: str, content: str) -> str:
        self.last_change = None
        if not isinstance(content, str):
            raise WorkspaceError("Inhalt (content) muss eine Zeichenkette sein.")
        encoded = content.encode("utf-8")
        if len(encoded) > MAX_WRITE_BYTES:
            raise WorkspaceError(f"Inhalt zu gross ({len(encoded)} Bytes, maximal {MAX_WRITE_BYTES}).")
        file_path = self.resolve(path)
        if file_path.exists() and file_path.is_dir():
            raise WorkspaceError("Pfad ist ein Ordner, keine Datei.")
        existed = file_path.is_file()
        old_text = self._read_text_for_diff(file_path) if existed else None
        file_path.parent.mkdir(parents=True, exist_ok=True)
        action = "aktualisiert" if existed else "erstellt"
        self._atomic_write(file_path, encoded)
        if not existed:
            change = self._make_change(file_path, "created", "", old_text, content)
            change["summary"] = f"Neue Datei erstellt · +{change['added']} Zeile(n)"
            self.last_change = change
        elif old_text is None:
            change = self._make_change(file_path, "updated", "", "", content)
            change["summary"] = f"Datei ueberschrieben · +{change['added']} Zeile(n)"
            self.last_change = change
        else:
            change = self._make_change(file_path, "updated", "", old_text, content)
            change["summary"] = f"Datei bearbeitet · +{change['added']} / -{change['removed']} Zeile(n)"
            self.last_change = change
        return f"Datei {action}: {self._display(file_path)} ({len(encoded)} Bytes)"

    def replace_in_file(self, path: str, old: str, new: str, count: int = 1) -> str:
        self.last_change = None
        if not isinstance(old, str) or not old:
            raise WorkspaceError("Zu ersetzender Text (old) muss eine nicht-leere Zeichenkette sein.")
        if not isinstance(new, str):
            raise WorkspaceError("Neuer Text (new) muss eine Zeichenkette sein.")
        file_path = self.resolve(path)
        if not file_path.is_file():
            return f"FEHLER: Datei nicht gefunden: {path}"
        if file_path.stat().st_size > MAX_READ_BYTES:
            raise WorkspaceError("Datei ist zu gross fuer replace_in_file (maximal 200 KB).")
        text = file_path.read_text(encoding="utf-8", errors="replace")
        occurrences = text.count(old)
        if occurrences == 0:
            return "FEHLER: Der zu ersetzende Text wurde nicht gefunden."
        limit = max(1, int(count or 1))
        updated = text.replace(old, new, limit)
        replaced = min(occurrences, limit)
        encoded = updated.encode("utf-8")
        if len(encoded) > MAX_WRITE_BYTES:
            raise WorkspaceError("Resultierende Datei ist zu gross (maximal 1 MB).")
        self._atomic_write(file_path, encoded)
        change = self._make_change(file_path, "replaced", "", text, updated)
        change["summary"] = f"{replaced} Ersetzung(en) · +{change['added']} / -{change['removed']} Zeile(n)"
        self.last_change = change
        return f"{replaced} Ersetzung(en) in {self._display(file_path)} vorgenommen."

    def delete_file(self, path: str) -> str:
        self.last_change = None
        file_path = self.resolve(path)
        if not file_path.exists():
            return f"FEHLER: Datei nicht gefunden: {path}"
        if file_path.is_dir():
            raise WorkspaceError("Ordner koennen nicht geloescht werden, nur einzelne Dateien.")
        old_text = self._read_text_for_diff(file_path)
        file_path.unlink()
        change = self._make_change(file_path, "deleted", "", old_text, "")
        change["summary"] = f"Datei geloescht · -{change['removed']} Zeile(n)"
        self.last_change = change
        return f"Datei geloescht: {self._display(file_path)}"

    def run_command(self, command: str, timeout: int = 60) -> str:
        self.last_change = None
        if not isinstance(command, str) or not command.strip():
            raise WorkspaceError("Argument 'command' muss eine nicht-leere Zeichenkette sein.")
        try:
            timeout_seconds = float(timeout or 60)
        except (TypeError, ValueError):
            timeout_seconds = 60.0
        timeout_seconds = max(1.0, min(timeout_seconds, 300.0))
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = os.environ.copy()
        venv_scripts = Path(__file__).resolve().parents[3] / ".venv" / "Scripts"
        if venv_scripts.is_dir():
            env["PATH"] = str(venv_scripts) + os.pathsep + env.get("PATH", "")
            env.setdefault("VIRTUAL_ENV", str(venv_scripts.parent))
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=str(self.root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
            env=env,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            partial = ""
            try:
                out, err = process.communicate(timeout=5)
                partial = "\n".join(part for part in ((out or "").strip(), (err or "").strip()) if part)
            except Exception:  # noqa: BLE001
                pass
            hint = f"\nAUSGABE BISHER:\n{partial[:MAX_COMMAND_CHARS]}" if partial else ""
            raise WorkspaceError(
                f"Befehl nach {int(timeout_seconds)} s abgebrochen (Timeout): {command}{hint}"
            ) from None
        output = "\n".join(part for part in ((stdout or "").strip(), (stderr or "").strip()) if part)
        lines = output.splitlines()
        clipped = ""
        if lines:
            clipped = "\n".join(lines[:MAX_COMMAND_LINES])
            if len(clipped) > MAX_COMMAND_CHARS:
                clipped = clipped[:MAX_COMMAND_CHARS]
            if len(lines) > MAX_COMMAND_LINES or len(output) > MAX_COMMAND_CHARS:
                clipped += "\n... (Ausgabe gekuerzt)"
        return f"Befehl: {command}\nExit-Code: {process.returncode}\nArbeitsordner: {self.root}\nAusgabe:\n{clipped or '(keine Ausgabe)'}"

    def execute(self, name: str, arguments: Dict[str, Any]) -> str:
        self.last_change = None
        if name not in TOOL_NAMES:
            raise WorkspaceError(f"Unbekanntes Tool: {name}")
        if not isinstance(arguments, dict):
            raise WorkspaceError("argumente muessen ein JSON-Objekt sein.")
        if name == "list_files":
            path = arguments.get("path") or "."
            return self.list_files(
                path=path,
                max_depth=arguments.get("max_depth", 3),
            )
        if name == "read_file":
            return self.read_file(
                path=arguments.get("path", ""),
                start_line=arguments.get("start_line", 1),
                max_lines=arguments.get("max_lines", 400),
            )
        if name == "write_file":
            if "content" not in arguments:
                raise WorkspaceError("Argument 'content' fehlt.")
            return self.write_file(
                path=arguments.get("path", ""),
                content=arguments.get("content"),
            )
        if name == "replace_in_file":
            old = arguments.get("old", arguments.get("old_text", arguments.get("search", "")))
            new_keys = [key for key in ("new", "new_text", "replacement") if key in arguments]
            if not old:
                raise WorkspaceError("Argument 'old' fehlt oder ist leer.")
            if not new_keys:
                raise WorkspaceError("Argument 'new' fehlt.")
            return self.replace_in_file(
                path=arguments.get("path", ""),
                old=old,
                new=arguments.get(new_keys[0]),
                count=arguments.get("count", 1),
            )
        if name == COMMAND_TOOL:
            return self.run_command(
                command=arguments.get("command", arguments.get("cmd", "")),
                timeout=arguments.get("timeout", 60),
            )
        return self.delete_file(path=arguments.get("path", ""))
