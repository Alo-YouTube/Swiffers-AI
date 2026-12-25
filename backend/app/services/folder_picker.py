"""Native folder picker for the local SWIFFERS backend."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def pick_directory(initial: Optional[str] = None, title: str = "Projektordner waehlen") -> Optional[str]:
    """Open the native folder dialog and return the selected folder or None."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
        root.update_idletasks()
        initial_dir = initial if initial and Path(initial).is_dir() else None
        selected = filedialog.askdirectory(
            parent=root,
            initialdir=initial_dir,
            title=title,
            mustexist=True,
        )
    finally:
        try:
            root.destroy()
        except Exception:  # noqa: BLE001
            pass
    if not selected:
        return None
    return Path(selected).resolve().as_posix()
