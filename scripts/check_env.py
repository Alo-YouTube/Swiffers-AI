"""Environment and compatibility check for the SWIFFERS project.

Usage:
    python scripts/check_env.py
    python scripts/check_env.py --json docs/environment_report.json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run(cmd: List[str]) -> Optional[str]:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (result.stdout or result.stderr).strip()
    return text.splitlines()[0] if text else None


def _version(package: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_report() -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "python": {
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "in_venv": sys.prefix != sys.base_prefix,
        },
        "os": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "tools": {
            "git": _run(["git", "--version"]),
            "node": _run(["node", "--version"]),
            "npm": _run(["npm.cmd" if platform.system() == "Windows" else "npm", "--version"]),
            "rustc": _run(["rustc", "--version"]),
            "cargo": _run(["cargo", "--version"]),
            "code": _run(["code.cmd" if platform.system() == "Windows" else "code", "--version"]),
        },
        "packages": {
            "torch": _version("torch"),
            "numpy": _version("numpy"),
            "pytest": _version("pytest"),
        },
        "cuda": {
            "available": False,
            "torch_version": None,
            "cuda_build": None,
            "device_count": 0,
            "devices": [],
            "arch_list": [],
        },
        "warnings": [],
    }

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on environment
        torch = None
        report["warnings"].append(f"PyTorch not importable: {exc}")

    if torch is not None:
        cuda = report["cuda"]
        cuda["torch_version"] = torch.__version__
        cuda["cuda_build"] = torch.version.cuda
        cuda["available"] = bool(torch.cuda.is_available())
        if cuda["available"]:
            cuda["device_count"] = torch.cuda.device_count()
            cuda["arch_list"] = list(torch.cuda.get_arch_list())
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                free, total = torch.cuda.mem_get_info(index)
                cuda["devices"].append(
                    {
                        "index": index,
                        "name": props.name,
                        "compute_capability": f"{props.major}.{props.minor}",
                        "total_vram_gb": round(total / 1024**3, 2),
                        "free_vram_gb": round(free / 1024**3, 2),
                        "multi_processor_count": props.multi_processor_count,
                        "bf16_supported_flag": bool(torch.cuda.is_bf16_supported()),
                    }
                )
                major = props.major
                compute = f"sm_{props.major}{props.minor}"
                cuda_build = str(torch.version.cuda or "")
                if major < 7 and not cuda_build.startswith("12.6"):
                    report["warnings"].append(
                        f"GPU {props.name} is pre-Volta but torch is built with CUDA {cuda_build}; "
                        "use the cu126 PyTorch wheels for Pascal/Kepler support."
                    )
                if major < 8 and compute not in report["cuda"]["arch_list"]:
                    report["warnings"].append(
                        f"GPU architecture {compute} is not listed in torch.cuda.get_arch_list()."
                    )
    else:
        report["warnings"].append("PyTorch missing: install torch==2.12.1+cu126 from the cu126 index.")

    if not report["tools"]["rustc"] or not report["tools"]["cargo"]:
        report["warnings"].append(
            "Rust toolchain not found: required later for Tauri (Phase 7). "
            "A C++ build toolchain (MSVC) is also required."
        )
    if shutil.which("cl") is None:
        report["warnings"].append("MSVC cl.exe not found in PATH: install VS Build Tools for Tauri/Rust.")
    if platform.system() == "Windows":
        report["warnings"].append(
            "Windows PowerShell may block npm.ps1: use npm.cmd or fix the execution policy."
        )
    return report


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check SWIFFERS development environment")
    parser.add_argument("--json", help="optional path to write the report as JSON")
    args = parser.parse_args(argv)

    report = collect_report()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nReport written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
