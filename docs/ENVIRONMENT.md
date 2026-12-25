# Umgebungsbericht (Kurzfassung)

Vollständiger maschinenlesbarer Bericht: [`environment_report.json`](environment_report.json)

Erzeugt mit:

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py --json docs\environment_report.json
```

## Ergebnis vom 2026-12-23

| Prüfung | Ergebnis |
| --- | --- |
| Python | 3.14.7 (CPython, 64-bit), in venv `D:\LLM\SWIFFERS\.venv` |
| OS | Windows 11 (Build 26300), AMD64 |
| Git | 2.54.0.windows.1 |
| Node / npm | v24.15.0 / 11.12.1 (via `npm.cmd`) |
| VS Code | 1.143.1 |
| Rust / Cargo | nicht gefunden |
| MSVC `cl.exe` | nicht im PATH |
| PyTorch | 2.12.1+cu126 |
| NumPy / pytest | 2.5.5 / 9.2.0 |
| CUDA verfügbar | **True** |
| GPU | NVIDIA GeForce GTX 1050 Ti, CC 6.1, 4,0 GB, frei ~3,28 GB |
| Torch-Arch-Liste | `sm_50 sm_60 sm_61 sm_70 sm_75 sm_80 sm_86 sm_90` |
| Warnungen | Rust/MSVC fehlen (Phase 7); npm.ps1 durch ExecutionPolicy blockiert |

## Einordnung

- Der installierte cu126-Build ist der **einzige** PyTorch-CUDA-Build, der Pascal
  (`sm_61`) unterstützt und damit auf der GTX 1050 Ti tatsächlich Kernel ausführt.
- Für die Phasen 4–6 sind keine weiteren Systeminstallationen nötig.
- Vor Phase 7: Rust + MSVC Build Tools nach Freigabe installieren.
