# Installationsplan und reproduzierbares Setup

Stand: 2026-12-23. Bereits ausgeführte Schritte sind markiert. Systemweite
Installationen erfolgen erst nach ausdrücklicher Freigabe.

## 0. Bereits vorhanden (nicht neu installieren)

- Windows 11, Python 3.14.7 (`py`), pip, Git 2.54, Node.js 24.15, npm 11.12.1,
  VS Code 1.143.1, WebView2 159, NVIDIA-Treiber 582.78.

## 1. Projekt und virtuelle Umgebung (erledigt)

```powershell
# Projektverzeichnis
cd D:\LLM\SWIFFERS

# Virtuelle Umgebung mit vorhandenem Python anlegen
py -m venv .venv

# Python der venv direkt aufrufen (keine ExecutionPolicy-Änderung nötig)
.\.venv\Scripts\python.exe --version
```

Hinweis: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` ist **nicht**
gesetzt. Deshalb im Projekt entweder `.\.venv\Scripts\python.exe` verwenden
oder in `cmd.exe` arbeiten. Die PowerShell-Policy wurde nicht verändert.

## 2. PyTorch + Testabhängigkeiten (erledigt)

```powershell
# Cache auf D: halten, weil C: nur ~28 GB frei hat
$env:PIP_CACHE_DIR = 'D:\LLM\.cache\pip'

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pinnt `torch==2.12.1+cu126` über den cu126-Index.
**Warum cu126?** Nur dieser Build enthält Pascal-Kernel (`sm_61`) für die
GTX 1050 Ti. Standard-PyPI-/cu128-/cu130-Wheels funktionieren auf dieser GPU nicht.

Verifikation:

```powershell
.\.venv\Scripts\python.exe scripts\check_env.py --json docs\environment_report.json
.\.venv\Scripts\python.exe -m pytest
```

## 3. Projektstruktur (erledigt)

Alle Verzeichnisse aus der Vorgabe wurden angelegt; `git init` ist erfolgt.
Ein Commit ist noch offen, weil `user.name`/`user.email` fehlen:

```powershell
# Nach Festlegung der Identität (lokal für dieses Repo):
git config user.name "<Name>"
git config user.email "<E-Mail>"
git add .
git commit -m "Phase 1-3: tokenizer, transformer, tests, docs"
```

## 4. Beispiel-Tokenizer (erledigt)

```powershell
.\.venv\Scripts\python.exe -m core.tokenizer.train_tokenizer `
  --input data\raw\sample_corpus.txt `
  --output data\tokenized\tokenizer_demo.json `
  --vocab-size 512 --min-frequency 2
```

Ergebnis: 500 Tokens (240 Merges), Roundtrip verifiziert. Das Demo-Vokabular ist
klein, weil die Demo-Korpusgröße nicht mehr Merges hergibt.

## 5. Phase 4 – Daten und Training (Kern erledigt, keine neuen Systempakete)

- Keine zusätzlichen Abhängigkeiten nötig (PyTorch + NumPy + Standardbibliothek).
- Trainingsdaten unter `data/raw/` ablegen und in `data/raw/SOURCES.md` lizenzieren.
- Datenpipeline, Trainingsloop und Checkpoints sind in `core/training/` implementiert.
- Befehle:

```powershell
# Daten aufbereiten (Beispiel Demo)
.\.venv\Scripts\python.exe -m core.training.data --tokenizer data\tokenized\tokenizer_demo.json --input data\raw\sample_corpus.txt --output data\tokenized\demo --val-ratio 0.2

# Training (Demo-Konfiguration; Resume mit --resume checkpoints\demo\final.pt)
.\.venv\Scripts\python.exe -m core.training.train --config config\train_demo.json

# Standardmodell auf eigenem Korpus
.\.venv\Scripts\python.exe -m core.training.train --config config\train_default.json
```

## 6. Phase 6 – Backend und App (erledigt)

Abhängigkeiten in `backend/requirements.txt` (`fastapi`, `uvicorn[standard]`,
`pydantic`, `httpx` für Tests) und zusätzlich in `requirements.txt` eingetragen;
in die Projekt-venv installiert:

```powershell
$env:PIP_CACHE_DIR = 'D:\LLM\.cache\pip'
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

App starten (FastAPI auf `127.0.0.1:8765` + Edge-App-Fenster):

```powershell
.\.venv\Scripts\python.exe run_app.py
# nur Server, ohne Browserfenster:
.\.venv\Scripts\python.exe run_app.py --port 8765 --no-browser
```

Beim Start wird automatisch die llama.cpp-Engine im Hintergrund gestartet (siehe
Abschnitt 6b). Der Legacy-Modus mit eigenem Checkpoint bleibt über
`create_app(runtime=ModelRuntime(...))` verfügbar und lädt dann
`checkpoints/demo/final.pt` (falls vorhanden), sonst `demo/best.pt` oder den
neuesten Checkpoint unter `checkpoints/`. Die Web-UI unter
`desktop/web/index.html` ist die Übergangslösung bis zur Tauri-App (Phase 7).
Keine systemweiten Änderungen.

## 6b. Open-Weights-Engine (erledigt, projektlokal)

Auf Nutzerwunsch nutzt die App lokale Open-Weights statt des eigenen Demo-Modells
(Regel „keine fremden Gewichte" gilt nur noch für `core/`). Alles liegt im
Projektordner und ist gitignored:

- `tools/llama.cpp/llama-server.exe` – llama.cpp Vulkan-Build b13660 (entpackt).
- `models/Qwen3VL-4B-Instruct-Q4_K_M.gguf` – 2.497.281.664 Bytes (SHA-256
  `66358cb1…30a0a`, Quelle `Qwen/Qwen3-VL-4B-Instruct-GGUF`, Apache-2.0).
- `models/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` – 453.974.304 Bytes (SHA-256
  `30ba2c7d…6bd06d`). Zusammen ~2,95 GB.
- Die früheren Dateien `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` (1.929.901.056 Bytes)
  und `mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf` (844.757.728 Bytes) liegen noch
  als Fallback in `models/` (~2,77 GB) und können gelöscht werden.
- `config/engine.json` – Port 8090, Kontext 4096, `gpu_layers` 36, `parallel` 1,
  6 Threads, Workspace `workspace`, Uploads `data/uploads`, Log
  `data/logs/llama-server.log`; `model`, `mmproj` und `model_name` zeigen auf
  Qwen3-VL-4B.
- Temp-Download-Cache `D:\LLM\.cache\dl` und leeres
  `D:\LLM\.cache\llama.cpp` wurden danach gelöscht; unabhängig davon bestehen
  `D:\LLM\.cache\pip` und `D:\LLM\.cache\tmp_ds` weiter.

Start und Prüfung:

```powershell
# App starten (bevorzugt natives Fenster, startet Backend + llama-server automatisch)
.\start.bat
# oder direkt die native C++-App
.\SWIFFERS.exe
# Python-Fallback / nur Backend ohne Fenster
.\.venv\Scripts\python.exe run_app.py --port 8765 --no-browser
```

- `SWIFFERS.exe` (Win32 + WebView2, C++17) liegt im Projektroot, daneben
  `WebView2Loader.dll`. Die Exe startet das Backend versteckt in einem Job Object
  (`data/logs/app.log`), wartet auf `/api/health` (Version 0.4.0) und öffnet
  `http://127.0.0.1:<port>/`. Beim Schließen des Fensters werden die von der Exe
  gestarteten Prozesse (Backend + llama-server) beendet; an eine bereits laufende
  kompatible Instanz wird nur angehängt. Ist Port 8765 durch ein anderes Programm
  belegt, wählt sie den nächsten freien Port.
- Neu bauen (nach Änderungen an `native/main.cpp`):
  `powershell -NoProfile -ExecutionPolicy Bypass -File native\build.ps1`
  (benötigt MinGW `g++`; das WebView2-SDK 1.0.4402.50 liegt in
  `third_party/webview2` und wird bei Bedarf vom Skript geladen).
- Der erste Start dauert ~6–7 s im Leerlauf (`/api/model/status`: `state`
  `starting` → `ready`); unter GPU-Fremdlast auch länger.
- Ist Port 8090 schon belegt (z. B. durch einen hängen gebliebenen
  `llama-server`), meldet die App das jetzt klar statt fälschlich „ready“;
  Prozess beenden oder Port in `config/engine.json` ändern.
- Log bei Problemen: `data/logs/llama-server.log`.
- Datei-Tools arbeiten nur in `workspace/` (absolute Pfade nur innerhalb davon);
  schreibende Aufrufe (`write_file`, `replace_in_file`, `delete_file`) warten auf
  Bestätigung im Chat (`POST /api/tools/approval`, Timeout 180 s), lesende
  (`list_files`, `read_file`) laufen direkt. Schreiben ist atomar, Lesen auf
  200 KB begrenzt.
- Jede Dateiänderung erscheint im Chat als Diff-Karte mit Dateipfad,
  Zusammenfassung (`+N / -N Zeilen`), Zeilennummern und rot/grünen Zeilen
  (`GET /api/workspace/tree` und `GET /api/workspace/file?path=...` versorgen das
  Datei-Panel rechts; Vorschau max. 50 KB). Diffs bleiben im Verlauf gespeichert.
- Bilder: PNG/JPEG/WebP als data-URL, max. 4 pro Nachricht, max. 8 MB; Ablage in
  `data/uploads/`, Abruf über `/api/uploads/<name>`.
- Die GTX 1050 Ti ist Pascal; Vulkan funktioniert, ist aber langsam und reagiert
  empfindlich auf andere GPU-Last (siehe `PROJECT_STATUS.md`).

## 7. Phase 7 – Desktop (native C++-Hülle erledigt)

Die Desktop-App ist als schlanke **native C++17-Hülle (Win32 + WebView2)** umgesetzt:
`native/main.cpp` → `SWIFFERS.exe` + `WebView2Loader.dll` (neben der Exe). Als
Toolchain reicht das vorhandene MinGW `g++` (UCRT); die WebView2 Runtime ist auf
Windows 11 vorinstalliert. Die Web-App bleibt in `desktop/web/index.html`, die
Hülle lädt sie aus dem lokalen FastAPI-Backend. Build:
`powershell -NoProfile -ExecutionPolicy Bypass -File native\build.ps1`.

Ein späterer **Tauri-2/React-Umbau** ist optional und weiter blockiert:
benötigt nach ausdrücklicher Freigabe Rust (`winget install Rustlang.Rustup`),
Visual Studio Build Tools (MSVC, Windows SDK) und Tauri-CLI (`npm.cmd install`).
Diese Punkte sind **noch nicht ausgeführt**.

## 8. Phase 8 – Dateiformate (teilweise erledigt)

- **Erledigt:** sandboxed Datei-Tools (`list_files`, `read_file`, `write_file`,
  `replace_in_file`, `delete_file`) auf `workspace/` mit Freigabe-Workflow,
  Diff-Anzeige mit Zusammenfassung, Workspace-Datei-Panel mit Vorschau;
  Bild-Upload und Vision über Qwen3-VL-4B.
- **Offen:** Import/Analyse von PDF/DOCX und Audit-Log. Kandidaten (reine
  Python-Pakete bevorzugen): `pypdf`, `python-docx`. Installation erst bei Bedarf
  in die venv; `requirements` werden ergänzt.

## 9. Bekannte Stolpersteine

| Problem | Lösung |
| --- | --- |
| `python`/`pip` nicht im PATH | `py`-Launcher bzw. `.\.venv\Scripts\python.exe` nutzen |
| `npm` blockiert (`npm.ps1`) | `npm.cmd` verwenden und nicht global die Policy ändern, solange nicht nötig |
| GPU „not available“ | falscher Torch-Build; `torch==2.12.1+cu126` installieren |
| OOM auf der GPU | Batch halbieren, `grad_accum_steps` verdoppeln, `seq_len` reduzieren |
| `pytest` startet nicht | aus Projektwurzel `D:\LLM\SWIFFERS` mit `.\.venv\Scripts\python.exe -m pytest` |
| Engine startet nicht / `state=error` | `data/logs/llama-server.log` prüfen; Port 8090 frei?; Pfade in `config/engine.json` prüfen |
| Engine sehr langsam | andere GPU-Apps schließen (Fremdlast drückt auf ~1 Tok/s); im Leerlauf ~12 Tok/s Text |
| Tool-Aufruf wird nicht ausgeführt | Freigabe-Karte im Chat bestätigen; URL-Filter erlaubt nur `workspace/`-relative Pfade |
