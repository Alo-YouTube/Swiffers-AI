"""Tests for the sandboxed workspace file tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.services.workspace import (
    MAX_READ_BYTES,
    MAX_WRITE_BYTES,
    Workspace,
    WorkspaceError,
)


@pytest.fixture()
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path / "workspace")


def test_write_read_list_replace_delete(workspace: Workspace) -> None:
    result = workspace.execute("write_file", {"path": "notizen/idee.txt", "content": "alpha\nbeta\n"})
    assert "erstellt" in result
    assert workspace.execute("read_file", {"path": "notizen/idee.txt"}).startswith("1: alpha")
    assert "notizen/idee.txt" in workspace.execute("list_files", {"path": "."})
    assert "notizen/" in workspace.execute("list_files", {"path": "."})
    assert "1 Ersetzung" in workspace.execute(
        "replace_in_file", {"path": "notizen/idee.txt", "old": "beta", "new": "gamma"}
    )
    assert "gamma" in workspace.execute("read_file", {"path": "notizen/idee.txt"})
    assert "geloescht" in workspace.execute("delete_file", {"path": "notizen/idee.txt"})
    assert "nicht gefunden" in workspace.execute("read_file", {"path": "notizen/idee.txt"})


def test_workspace_prefix_is_tolerated(workspace: Workspace) -> None:
    workspace.execute("write_file", {"path": "workspace/hallo.txt", "content": "moin"})
    assert "moin" in workspace.execute("read_file", {"path": "workspace/hallo.txt"})
    assert (workspace.root / "hallo.txt").read_text(encoding="utf-8") == "moin"
    assert workspace.resolve("workspace") == workspace.root
    assert workspace.resolve('"workspace/hallo.txt"') == workspace.root / "hallo.txt"
    assert workspace.resolve("workspace\\hallo.txt") == workspace.root / "hallo.txt"


def test_absolute_path_inside_workspace_allowed(workspace: Workspace) -> None:
    target = workspace.root / "notizen" / "absolut.txt"
    result = workspace.execute("write_file", {"path": str(target), "content": "ok"})
    assert "erstellt" in result
    assert target.read_text(encoding="utf-8") == "ok"
    assert "ok" in workspace.execute("read_file", {"path": str(target)})


def test_write_file_requires_content_and_cleans_temp(workspace: Workspace) -> None:
    with pytest.raises(WorkspaceError):
        workspace.execute("write_file", {"path": "leer.txt"})
    assert not (workspace.root / "leer.txt").exists()
    workspace.execute("write_file", {"path": "a.txt", "content": "abc"})
    assert [p.name for p in workspace.root.iterdir()] == ["a.txt"]


@pytest.mark.parametrize(
    "path",
    ["../secret.txt", "..\\secret.txt", "a/../../secret.txt", "/etc/passwd", "C:\\Windows\\win.ini", ""],
)
def test_unsafe_paths_are_rejected(workspace: Workspace, path: str) -> None:
    with pytest.raises(WorkspaceError):
        workspace.resolve(path)


def test_symlink_escape_is_rejected(workspace: Workspace, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("geheim", encoding="utf-8")
    link = workspace.root / "link.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this system")
    with pytest.raises(WorkspaceError):
        workspace.resolve("link.txt")


def test_read_limits_and_line_range(workspace: Workspace) -> None:
    content = "\n".join(f"zeile {i}" for i in range(1, 21))
    workspace.write_file("lang.txt", content)
    result = workspace.read_file("lang.txt", start_line=5, max_lines=3)
    assert "5: zeile 5" in result
    assert "7: zeile 7" in result
    assert "zeile 8" not in result
    assert "Zeilen 5-7 von 20" in result


def test_read_truncates_large_file(workspace: Workspace) -> None:
    workspace.write_file("gross.txt", "x" * (MAX_READ_BYTES + 100))
    result = workspace.read_file("gross.txt")
    assert "gekuerzt" in result
    (workspace.root / "sehr_gross.txt").write_bytes(b"y" * (MAX_READ_BYTES * 5))
    result2 = workspace.read_file("sehr_gross.txt")
    assert "gekuerzt" in result2
    assert len(result2) < MAX_READ_BYTES + 500


def test_read_binary_file_is_refused_and_range_beyond_end(workspace: Workspace) -> None:
    (workspace.root / "daten.bin").write_bytes(b"\x00\x01\x02\x03")
    assert "Binaerdatei" in workspace.read_file("daten.bin")
    workspace.write_file("kurz.txt", "eins\nzwei")
    result = workspace.read_file("kurz.txt", start_line=10)
    assert "keine Zeilen im Bereich" in result
    assert "(leer)" in result


def test_write_size_limit(workspace: Workspace) -> None:
    with pytest.raises(WorkspaceError):
        workspace.write_file("zu_gross.txt", "x" * (MAX_WRITE_BYTES + 1))


def test_unknown_tool_and_directory_delete(workspace: Workspace) -> None:
    with pytest.raises(WorkspaceError):
        workspace.execute("rm_rf", {"path": "."})
    (workspace.root / "ordner").mkdir()
    with pytest.raises(WorkspaceError):
        workspace.execute("delete_file", {"path": "ordner"})


def test_replace_missing_text_and_count(workspace: Workspace) -> None:
    workspace.write_file("a.txt", "eins eins eins")
    assert "nicht gefunden" in workspace.replace_in_file("a.txt", "zwei", "drei")
    assert "2 Ersetzung" in workspace.replace_in_file("a.txt", "eins", "zwei", count=2)
    assert (workspace.root / "a.txt").read_text(encoding="utf-8") == "zwei zwei eins"


def test_replace_accepts_alias_arguments(workspace: Workspace) -> None:
    workspace.write_file("b.txt", "hallo welt")
    result = workspace.execute("replace_in_file", {"path": "b.txt", "old_text": "welt", "new_text": "mond"})
    assert "1 Ersetzung" in result
    assert (workspace.root / "b.txt").read_text(encoding="utf-8") == "hallo mond"
    with pytest.raises(WorkspaceError):
        workspace.execute("replace_in_file", {"path": "b.txt", "old": "mond"})


def test_workspace_reports_diff_for_create_replace_update_delete(workspace: Workspace) -> None:
    workspace.execute("write_file", {"path": "src/app.py", "content": "def a():\n    return 1\n"})
    change = workspace.last_change
    assert change is not None
    assert change["path"] == "src/app.py"
    assert change["action"] == "created"
    assert change["added"] == 2 and change["removed"] == 0
    assert "Neue Datei" in change["summary"]
    assert [row["t"] for row in change["diff"]] == ["add", "add"]
    assert change["diff"][0]["new"] == 1 and change["diff"][0]["text"] == "def a():"

    workspace.execute("replace_in_file", {"path": "src/app.py", "old": "return 1", "new": "return 2"})
    change = workspace.last_change
    assert change is not None
    assert change["action"] == "replaced"
    assert change["added"] == 1 and change["removed"] == 1
    assert "1 Ersetzung" in change["summary"]
    kinds = [row["t"] for row in change["diff"]]
    assert "del" in kinds and "add" in kinds
    removed = next(row for row in change["diff"] if row["t"] == "del")
    added = next(row for row in change["diff"] if row["t"] == "add")
    assert removed["text"] == "    return 1" and removed["old"] == 2
    assert added["text"] == "    return 2" and added["new"] == 2

    workspace.execute("write_file", {"path": "src/app.py", "content": "def a():\n    return 3\n"})
    change = workspace.last_change
    assert change is not None and change["action"] == "updated"
    assert change["added"] == 1 and change["removed"] == 1
    assert "bearbeitet" in change["summary"]

    workspace.execute("delete_file", {"path": "src/app.py"})
    change = workspace.last_change
    assert change is not None and change["action"] == "deleted"
    assert change["removed"] == 2 and change["added"] == 0
    assert all(row["t"] in ("del", "gap") for row in change["diff"])


def test_workspace_tree_and_preview(workspace: Workspace) -> None:
    workspace.write_file("src/main.py", "print('hi')\n")
    workspace.write_file("notiz.txt", "einkauf")
    tree = workspace.list_tree()
    files = [entry for entry in tree["entries"] if entry["type"] == "file"]
    dirs = [entry for entry in tree["entries"] if entry["type"] == "dir"]
    assert sorted(entry["path"] for entry in files) == ["notiz.txt", "src/main.py"]
    assert [entry["path"] for entry in dirs] == ["src"]
    preview = workspace.preview_file("src/main.py")
    assert preview["path"] == "src/main.py"
    assert preview["content"] == "print('hi')\n"
    assert preview["truncated"] is False
    with pytest.raises(WorkspaceError):
        workspace.preview_file("../secret.txt")


def test_run_command_executes_in_workspace(workspace: Workspace) -> None:
    workspace.write_file("src/hello.py", "print('hallo welt')\n")
    result = workspace.execute("run_command", {"command": "python src/hello.py"})
    assert "Exit-Code: 0" in result
    assert "hallo welt" in result
    assert "Befehl: python src/hello.py" in result
    assert workspace.last_change is None
    failed = workspace.execute("run_command", {"command": "python -c \"import sys; sys.exit(3)\""})
    assert "Exit-Code: 3" in failed
    mixed = workspace.execute("run_command", {"command": "python -c \"import sys; print('out'); print('err', file=sys.stderr)\""})
    assert "out" in mixed and "err" in mixed


def test_run_command_timeout_and_validation(workspace: Workspace) -> None:
    with pytest.raises(WorkspaceError):
        workspace.execute("run_command", {"command": "   "})
    with pytest.raises(WorkspaceError):
        workspace.execute("run_command", {})
    slow = "python -c \"import time; print('start', flush=True); time.sleep(5)\""
    with pytest.raises(WorkspaceError) as excinfo:
        workspace.execute("run_command", {"command": slow, "timeout": 1})
    assert "Timeout" in str(excinfo.value)
    assert "start" in str(excinfo.value)
