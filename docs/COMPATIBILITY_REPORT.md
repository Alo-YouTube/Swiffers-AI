# Kompatibilitätsbericht – Entwicklungsumgebung

Erstellt: 2026-12-23 · Quelle: `scripts/check_env.py`, `nvidia-smi`, `docs/environment_report.json`

## 1. Gemessene Ausgangslage

| Komponente | Befund |
| --- | --- |
| Betriebssystem | Windows 11, Build 26300 (64-bit) |
| CPU | Intel Xeon W-1250P, 6 Kerne / 12 Threads |
| RAM | 31,7 GB |
| GPU | NVIDIA GeForce GTX 1050 Ti, 4 GB VRAM, Compute Capability **6.1 (Pascal)** |
| NVIDIA-Treiber | 582.78; `nvidia-smi` meldet max. CUDA 13.0 (Treiber, kein Toolkit) |
| Freier VRAM (Messung) | ca. 3,2–3,3 GB (Desktop-Anwendungen belegten ~1,4 GB) |
| Python | 3.14.7 (CPython, 64-bit), `py`-Launcher, Pfad `%LOCALAPPDATA%\Python\pythoncore-3.14-64` |
| pip | 26.2.1 (im venv) |
| Git | 2.54.0.windows.1 |
| Node.js | v24.15.0 |
| npm | 11.12.1 (nur über `npm.cmd` nutzbar; `npm.ps1` durch ExecutionPolicy blockiert) |
| VS Code | 1.143.1 (`code.cmd` verfügbar) |
| WebView2 | 159.0.4402.78 (für Tauri vorhanden) |
| Rust / Cargo | **nicht installiert** |
| MSVC `cl.exe` | **nicht im PATH** (VS Build Tools nicht gefunden) |
| CUDA Toolkit | nicht installiert – für PyTorch-Wheels nicht erforderlich |
| Speicherplatz | C: 28,1 GB frei; D: 1.777,6 GB frei (Projekt + venv + Cache auf D:) |

Die vorhandene Python-Installation und VS Code wurden **nicht** neu installiert.

## 2. GPU-/CUDA-Kompatibilität (entscheidend)

- Die GTX 1050 Ti ist eine **Pascal**-GPU mit `sm_61`. Sie besitzt keine
  BF16-Tensor-Cores und keine Flash-Attention-Hardware.
- PyTorch-Wheels mit **CUDA 12.8 / 12.9 / 13.0 enthalten keine Pascal-Kernel**
  (offline compilation für Maxwell/Pascal wurde entfernt). Sie installieren zwar,
  scheitern aber zur Laufzeit mit „no kernel image is available“.
- **Nur die cu126-Builds** (CUDA 12.6) enthalten `sm_61` und laufen auf Pascal.
- PyTorch 2.12 unterstützt Python 3.14; für Python 3.14 existiert ein
  `torch 2.12.1+cu126`-Wheel für Windows.
- Der Treiber 582.78 unterstützt CUDA 12.6 vollständig (abwärtskompatibel).

### Installierter Build

```
torch 2.12.1+cu126   (Index: https://download.pytorch.org/whl/cu126)
numpy 2.5.5
pytest 9.2.0
```

### Verifikation (tatsächlich ausgeführt)

```
torch.cuda.is_available()        -> True
Gerät                            -> NVIDIA GeForce GTX 1050 Ti
Compute Capability               -> (6, 1)
torch.cuda.get_arch_list()       -> sm_50, sm_60, sm_61, sm_70, sm_75, sm_80, sm_86, sm_90
CUDA-Matmul 256x256              -> erfolgreich
CUDA-Test (Forward/Backward/Step)-> bestanden (pytest)
Benchmark fp16, Batch 8, Seq 256 -> ca. 0,07 s/Step, ~29k Tokens/s,
                                    Peak 0,30 GB allokiert / 0,34 GB reserviert
```

Hinweis: Der Benchmark nutzt zufällige Daten und denselben Batch; er ist eine
Orientierung für die Machbarkeit, keine Garantie für reale Trainingsläufe.

### Präzision

- **Empfohlen:** FP16 mit `torch.amp.autocast('cuda', dtype=torch.float16)` und
  `GradScaler` (auf Pascal verifiziert).
- `torch.cuda.is_bf16_supported()` meldet in diesem Build `True` und ein
  BF16-Matmul läuft durch; Pascal hat jedoch **keine nativen BF16-Kerne**.
  BF16 wird daher nicht als Standard verwendet.
- CPU-Fallback ist jederzeit möglich (`device="cpu"`), da der gesamte Modellcode
  geräteunabhängig ist.

## 3. Kompatibilitätsmatrix

| Komponente | Version | Windows 11 | GTX 1050 Ti (sm_61) | Bewertung |
| --- | --- | --- | --- | --- |
| Python | 3.14.7 | ja | – | geeignet |
| PyTorch cu126 | 2.12.1 | ja | ja (`sm_61`) | **empfohlen** |
| PyTorch cu128/cu130 | ≥2.9 | ja | nein (Pascal fehlt) | **nicht verwenden** |
| NumPy | 2.5.5 | ja | – | geeignet |
| FastAPI/Pydantic | – | ja | – | geplant Phase 6, Python-3.14-Kompatibilität beim Installieren prüfen |
| Node.js/npm | 24.15 / 11.12 | ja | – | geeignet (npm.cmd) |
| Tauri 2 | – | ja | – | **blockiert**, bis Rust + MSVC Build Tools installiert sind |
| WebView2 | 159 | ja | – | vorhanden |
| SQLite | 3.50.4 (Python) | ja | – | geeignet |
| Rust | fehlt | ja | – | muss für Phase 7 installiert werden (systemweit, Bestätigung nötig) |

## 4. Risiken und Einschränkungen

1. **4 GB VRAM, geteilt mit Windows-Desktop:** Effektiv ~3,2 GB frei. Das
   Standardmodell braucht im Benchmark nur ~0,34 GB reserviert; Puffer bleibt.
   Bei OOM: Batch halbieren und Gradient Accumulation verdoppeln.
2. **C: hat nur ~28 GB frei:** venv, pip-Cache und Projekt liegen auf D:.
   Temporäre Dateien nicht auf C: anlegen.
3. **Kein Rust/MSVC:** Phase 7 (Desktop) erfordert eine Systeminstallation
   (`rustup`, VS Build Tools mit C++-Workload). Das ist erst nach Freigabe
   durchzuführen.
4. **PowerShell ExecutionPolicy:** `npm.ps1` ist blockiert. Im Projekt
   `npm.cmd` verwenden oder (nach Freigabe) `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
5. **Keine vortrainierten Gewichte:** Das Modell startet bei zufälliger
   Initialisierung; Qualität hängt vollständig von Datenmenge und Trainingszeit ab.
6. **Python 3.14 ist sehr neu:** Einzelne Ökosystem-Pakete (z. B. PDF/DOCX-Tools
   in Phase 8) haben evtl. noch keine Wheels. Dann auf reine Python-Pakete
   ausweichen oder eine separate kompatible Python-Version prüfen.
7. **Git-Identität fehlt:** Commits sind erst möglich, nachdem `user.name` und
   `user.email` gesetzt sind (lokal oder global).

## 5. Ergebnis

Die Umgebung ist für die Phasen 1–6 (Tokenizer, Transformer, Training,
Inferenz, Backend) **vollständig geeignet**. Für Phase 7 fehlen Rust und MSVC;
für Phase 8 sind die Format-Bibliotheken beim Start der Phase zu prüfen.
