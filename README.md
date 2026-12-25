# SWIFFERS – lokale KI-Plattform

Eigenständiges Projekt für einen lokalen KI-Assistenten auf Windows 11
(GTX 1050 Ti, 4 GB VRAM), vollständig lokal und per Doppelklick startbar.

- **App-Engine (aktuell):** llama.cpp (Vulkan-Build b13660) mit Open-Weights-Modell
  **Qwen3-VL-4B-Instruct (Q4_K_M)** + Vision-Projektor **mmproj (Q8_0)**.
  Damit funktionieren echter Chat, Bildverstehen und sandboxed Datei-Tools
  (Schreiben nur nach Bestätigung).
- **Eigenes Modell (Forschung/Zweitmodell):** Byte-BPE-Tokenizer, Transformer,
  Trainingspipeline und Inferenz in `core/` bleiben erhalten; das Demo-Modell ist
  aber kein Assistent.

> Arbeitsname: SWIFFERS (finaler Name ALO/SWIFFERS noch offen).
> Die frühere Regel „keine fremden Gewichte" wurde auf Wunsch bewusst aufgehoben:
> Die App nutzt lokale Open-Weights-Gewichte, das eigene Modell bleibt Forschungsprojekt.

## Aktueller Stand (2026-12-23)

- **Phase 1 erledigt:** Umgebungsanalyse, Kompatibilitätsbericht, Struktur, venv,
  PyTorch-CUDA-Build für Pascal verifiziert.
- **Phase 2 erledigt:** eigener Byte-Level-BPE-Tokenizer mit Trainer, CLI, Tests
  und Demo-Vokabular.
- **Phase 3 erledigt:** eigener Decoder-only-Transformer (5,9 Mio. Parameter),
  Forward/Backward/Loss, Kausalität, Save/Load, CUDA-Step getestet.
- **Phase 4 Kern erledigt:** Datenpipeline (Reinigung, Dedup, Split, `uint16`-Bins),
  Trainingsloop mit FP16-AMP, Gradient Accumulation, AdamW, Cosine-Schedule,
  Eval, atomaren Checkpoints und Resume.
- **Phase 5 Kern erledigt:** Checkpoint-Laden, Sampling (Greedy/Temperatur/Top-k/
  Top-p/Repetition Penalty), Streaming-Generierung, Seed.
- **Phase 6 App erledigt (Web-UI + native C++-Hülle):** FastAPI-Backend mit
  SSE-Chat, SQLite-Verlauf, Modellverwaltung und dunkler Web-App im
  Claude-Code/Codex-Look; `SWIFFERS.exe` (Win32 + WebView2, C++) startet das
  Backend automatisch und öffnet die App als eigenes Fenster. Start per
  Doppelklick auf `SWIFFERS.exe` oder `start.bat`; `run_app.py` bleibt Fallback.
- **Open-Weights-Engine integriert:** `LlamaEngine` startet `llama-server.exe`
  automatisch (Port 8090), streamt Antworten, lädt bis zu 4 Bilder pro Nachricht
  (PNG/JPEG/WebP, max. 8 MB) und führt Datei-Tools im Ordner `workspace/` aus.
  Schreibende Tools (`write_file`, `replace_in_file`, `delete_file`) und
  Shell-Befehle (`run_command`) warten auf ausdrückliche Freigabe im Chat;
  lesende (`list_files`, `read_file`) laufen direkt. Jeder Chat merkt sich
  seinen eigenen Projektordner (`conversations.workspace`), der oben rechts
  oder im Arbeitsordner-Panel gewechselt wird; Tools und Befehle laufen
  ausschließlich in diesem Ordner. Der Ordner-Button öffnet den nativen
  Windows-Ordnerdialog (`POST /api/workspace/pick`), der Browser-Dialog bleibt Fallback.
- **Tool-Protokoll:** Unabhängig von Template-Tools verlangt der Systemprompt einen
  `<tool_call>{...}</tool_call>`-Block, der im Backend geparst wird; Ergebnisse gehen
  als `TOOL_RESULT` zurück. Tools werden nur bei ausdrücklicher Datei-/Ordneranfrage
  genutzt – normale Fragen und Bildbeschreibungen beantwortet das Modell direkt.
- **Diff-Anzeige & Datei-Panel:** Jede Dateiänderung liefert eine Zusammenfassung
  (`+N / -N Zeilen`) und einen rot/grünen Diff mit Zeilennummern im Chat; die
  Änderungen werden im Verlauf gespeichert. Rechts zeigt das Workspace-Panel den
  Datei-Baum, Klick öffnet eine Vorschau (`/api/workspace/tree`, `/api/workspace/file`);
  Code-Blöcke haben einen Kopieren-Button.
- **119 Tests bestanden, 1 übersprungen** (Symlink-Test unter Windows; insgesamt
  120 Tests); Legacy-Modus mit eigenem Modell bleibt über `create_app(runtime=...)` testbar.
- **Tool-Aufrufe gehärtet:** Tool-Runden erhalten mindestens 3072 Token-Puffer
  (dynamisch auf den 4096-Kontext begrenzt); abgeschnittene/unvollständige
  Tool-Aufrufe werden mit klarer Fehlermeldung abgelehnt statt als Roh-JSON
  gespeichert, und Tool-Aufrufe nach kurzem Vorwort werden weiterhin erkannt.
- **Workspace-Tools gehärtet:** atomare Schreibvorgänge, Lesen mit striktem
  200-KB-Limit (lädt nie die ganze Datei), Binärdatei-Schutz, absolute Pfade nur
  innerhalb des Workspace, Pfade in Anführungszeichen/Backticks und `workspace/`-
  Präfix werden toleriert, `replace_in_file` akzeptiert auch `old_text`/`new_text`.
- **Eigenes Modell trainiert (Forschung):** 256 Project-Gutenberg-Werke (90,6 MB,
  DE/EN, Quellen in `data/raw/SOURCES.md`), Tokenizer-Vokabular 4096, `model_tiny`
  (5,9 Mio. Parameter) 6000 Steps auf CUDA: Val-Loss **3,867**, Perplexity **47,8**
  (`checkpoints/corpus/final.pt`, Samples in `checkpoints/corpus/samples.txt`).
  Es lernt Rechtschreibung/Phrasen, bleibt aber **kein Assistent**; die App nutzt
  weiterhin Qwen3-VL-4B. Für die App auf der GTX 1050 Ti gemessen im Leerlauf:
  Start ~6–7 s, Tool-Turn (write_file mit Freigabe) ~6,5 s, Bildbeschreibung ~9,3 s;
  bei hoher Fremd-GPU-Last oder langen Tool-Aufrufen bricht die Geschwindigkeit stark ein.

Details: [PROJECT_STATUS.md](PROJECT_STATUS.md) · [Roadmap](docs/ROADMAP.md)

## Installer (Windows)

Der Offline-Installer `dist\Swiffers-Setup-0.4.0.exe` (ca. 2,9 GB) enthaelt die App inklusive portablem Python, llama.cpp, Modell und WebView2-Bootstrapper. Er installiert ohne Adminrechte nach `%LOCALAPPDATA%\Programs\Swiffers` und legt Startmenue-Eintraege an.

Download: [GitHub Release v0.4.0](https://github.com/Alo-YouTube/Swiffers-AI/releases/tag/v0.4.0) – dort `Install-Swiffers.cmd` herunterladen und ausfuehren. Das Skript laedt die Installer-Teile automatisch, prueft die SHA256-Pruefsumme und startet die Installation.

- Voraussetzung: Windows 10/11 x64, ca. 3 GB freier Speicher; empfohlen ist eine Vulkan-faehige GPU (getestet auf GTX 1050 Ti mit 4 GB VRAM)
- WebView2 Runtime wird bei Bedarf automatisch nachinstalliert
- Deinstallation ueber Windows-Einstellungen; `data\` und `workspace\` bleiben dabei erhalten
- Installer neu bauen: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_installer.ps1` (erzeugt `dist\Swiffers-Setup-0.4.0.exe`)

## Schnellstart

```powershell
cd D:\LLM\SWIFFERS
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe -m pytest
```

App starten: **`SWIFFERS.exe` doppelklicken** (oder `start.bat`, das bevorzugt
die Exe startet). Die Exe öffnet ein natives Fenster (WebView2), startet das
Backend bei Bedarf versteckt (Log `data/logs/app.log`) und beendet es beim
Schließen wieder. Läuft SWIFFERS bereits auf Port 8765 (Version 0.4.0), wird
die laufende Instanz angebunden; ist der Port durch ein anderes Programm belegt,
wählt die Exe den nächsten freien Port. Die Engine startet automatisch im
Hintergrund. Python-Fallback:

```powershell
.\.venv\Scripts\python.exe run_app.py
# ohne Browserfenster / anderer Port:
.\.venv\Scripts\python.exe run_app.py --port 8765 --no-browser
```

Voraussetzungen für die App-Engine (bereits im Projekt vorhanden, gitignored):

- `tools/llama.cpp/llama-server.exe` (Vulkan-Build b13660)
- `models/Qwen3VL-4B-Instruct-Q4_K_M.gguf` (~2,50 GB)
- `models/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` (~454 MB)
- Die früheren Qwen2.5-VL-3B-Dateien (~2,77 GB) liegen noch als Fallback in
  `models/` und können gelöscht werden, wenn nichts mehr auf sie zeigt.

Konfiguration: `config/engine.json` (Port 8090, Kontext 4096, `gpu_layers` 36,
`workspace`, `uploads`, Log `data/logs/llama-server.log`).

Backend-Abhängigkeiten (bereits installiert):

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Demo-Tokenizer trainieren:

```powershell
.\.venv\Scripts\python.exe -m core.tokenizer.train_tokenizer `
  --input data\raw\sample_corpus.txt `
  --output data\tokenized\tokenizer_demo.json `
  --vocab-size 512 --min-frequency 2
```

> Immer `.\.venv\Scripts\python.exe` verwenden (venv auf D:, Python 3.14).
> `npm` ggf. als `npm.cmd` aufrufen.

## Projektstruktur

```
SWIFFERS/
├── desktop/
│   ├── web/index.html        Web-UI im Claude-Code/Codex-Look (aktiv)
│   └── README.md             Tauri 2 + React + TypeScript (Phase 7, blockiert)
├── backend/
│   ├── app/main.py           FastAPI-App, SSE-Chat, Uploads, Approval-Endpunkt
│   ├── app/schemas.py        Pydantic-Modelle
│   ├── app/services/         llama.cpp-Engine (llm_engine.py), Workspace-Tools
│   │                         (workspace.py), Freigaben (approvals.py),
│   │                         Legacy-Modellverwaltung (runtime.py), SQLite (db.py)
│   └── requirements.txt
├── native/
│   ├── main.cpp              Win32 + WebView2-Launcher (C++17)
│   └── build.ps1             baut SWIFFERS.exe (MinGW g++, WebView2 SDK)
├── third_party/webview2/     WebView2 SDK 1.0.4402.50 (gitignored)
├── tools/llama.cpp/          llama-server.exe (Vulkan b13660, gitignored)
├── models/                   Qwen3-VL-4B GGUF + mmproj (gitignored)
├── workspace/                Sandbox-Ordner für Datei-Tools
├── config/engine.json        Engine-Konfiguration
├── core/
│   ├── tokenizer/            eigener BPE-Tokenizer + Trainer (fertig)
│   ├── model/                Transformer + Config (fertig)
│   ├── training/             Datenpipeline, Loop, Checkpoints (fertig)
│   ├── inference/            Laden, Sampling, Streaming-Generierung (fertig)
│   ├── evaluation/           Metriken (offen)
│   └── vision/               Platzhalter (Phase 10)
├── data/raw|processed|tokenized/
├── checkpoints/              Demo-Checkpoints (gitignored)
├── config/                   Modell-, Tokenizer-, Trainings-, Engine-Configs
├── tests/                    pytest-Suite (120 Tests)
├── docs/                     Architektur, Kompatibilität, Installation, Training
├── scripts/check_env.py
├── SWIFFERS.exe              native Desktop-App (Win32 + WebView2, build.ps1)
├── WebView2Loader.dll        WebView2-Loader (neben der Exe erforderlich)
├── start.bat                 Doppelklick-Launcher (bevorzugt SWIFFERS.exe)
├── run_app.py                Python-Fallback (FastAPI + Edge-App-Fenster)
├── requirements.txt
└── PROJECT_STATUS.md
```

## Technologiestack

| Bereich | Technologie | Status |
| --- | --- | --- |
| Sprache/ML | Python 3.14, PyTorch 2.12.1+**cu126** | installiert |
| Tokenizer | eigener Byte-BPE (keine Fremdbibliothek) | fertig |
| App-Engine | llama.cpp Vulkan b13660 + Qwen3-VL-4B-Instruct Q4_K_M + mmproj Q8_0 | integriert |
| Eigenes Modell | eigener Decoder-Transformer, 5,9 Mio. Parameter | Forschung/Zweitmodell |
| Backend | FastAPI, Pydantic, SQLite, Sandbox-Tools, Approval-Registry | fertig |
| App/UI | HTML/JS-Web-UI im nativen C++/WebView2-Fenster (`SWIFFERS.exe`) | fertig, nutzbar (Doppelklick) |
| Desktop | C++17 Win32 + WebView2 (MinGW g++) | fertig; Tauri 2 optional/später (Rust/MSVC fehlen) |
| Versionierung | Git | Repo initialisiert, Identität fehlt noch |

**Wichtig zur GPU:** Die GTX 1050 Ti ist Pascal (`sm_61`). Nur PyTorch-`cu126`-Builds
enthalten passende Kernel. Standard-`pip install torch` (cu128/cu130) läuft auf
dieser GPU **nicht**. Siehe [Kompatibilitätsbericht](docs/COMPATIBILITY_REPORT.md).

## Dokumentation

- [Architektur](docs/ARCHITECTURE.md)
- [Kompatibilitätsbericht](docs/COMPATIBILITY_REPORT.md)
- [Installation](docs/INSTALLATION.md)
- [Trainingskonfiguration für 4 GB VRAM](docs/TRAINING.md)
- [Roadmap](docs/ROADMAP.md)
- [Umgebungsbericht (JSON)](docs/environment_report.json)

## Grundsätze

- App-Engine nutzt lokale Open-Weights-Gewichte (Qwen3-VL-4B, Apache-2.0);
  die frühere Regel „keine fremden Gewichte" gilt nur noch für das eigene
  Forschungsmodell in `core/`.
- Keine kostenpflichtigen API-Abhängigkeiten; alles lokal ausführbar.
- Trainingsdaten nur aus rechtmäßig nutzbaren Quellen; Quellen werden dokumentiert.
- Keine Testergebnisse ohne tatsächliche Ausführung.
- Systemweite Installationen nur nach Freigabe.
