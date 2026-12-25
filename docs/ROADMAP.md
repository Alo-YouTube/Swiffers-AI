# Entwicklungsplan (Roadmap)

Stand: 2026-12-23

| Phase | Inhalt | Status | Exit-Kriterium |
| --- | --- | --- | --- |
| 1 | Umgebungsanalyse, Kompatibilität, Projektstruktur, venv | **erledigt** | GPU verifiziert, cu126-Torch läuft, Struktur + Doku stehen |
| 2 | Eigener BPE-Tokenizer + Tests + erste Textdaten | **erledigt** | Roundtrip Deutsch/Englisch/Code, Training deterministisch, Demo-Tokenizer erzeugt |
| 3 | Transformer-Architektur, Forward, Loss, Tests | **erledigt** | 5,9-Mio.-Modell, Kausalität/Backward/Save-Load/CUDA getestet |
| 4 | Trainingspipeline, Checkpoints, Validation, GPU-Optimierung | **Kern erledigt** | Demo-Lauf auf 2-KB-Korpus mit sinkendem Train-Loss, Resume/Checkpoints getestet; echter Korpus offen |
| 5 | Inferenz: Laden, Sampling, Generierung, Evaluation | **Kern erledigt** (ohne KV-Cache) | Textgenerierung aus Checkpoint, Temperatur/Top-k/Top-p, Seed, Streaming; Evaluation offen |
| 6 | Backend: FastAPI, Chat, Streaming, Modellverwaltung | **erledigt** (Web-UI) | `/api/health`, Modell laden/entladen, SSE-Chat, SQLite-Verlauf, API-Tests; UI über `run_app.py` |
| 7 | Desktop-App: native C++/WebView2-Hülle (Tauri optional) | **erledigt** (`SWIFFERS.exe`) | App startet, führt Chat gegen lokales Backend, Verlauf + Einstellungen |
| 8 | Dateiverarbeitung: Import, Analyse, Bearbeitung, Export | **teilweise erledigt** | Workspace-Tools + Freigabe + Diff-Anzeige + Datei-Panel erledigt; PDF/DOCX-Import und Audit-Log offen |
| 9 | Modellverbesserung: Instruction-Tuning, Qualitätsmessung | teilweise erledigt (App-Engine) | App nutzt Qwen3-VL-4B mit Text-Tool-Protokoll (Tools nur auf Dateianfrage); eigenes Modell: Instruction-Tuning/Evaluation offen |
| 10 | Multimodalität / Vision | **teilweise erledigt** | Bild-Upload (bis 4 Bilder) + Qwen3-VL-4B-Vision in der Web-App; eigene Vision für `core/` offen |

## Nächste konkrete Schritte

1. **Engine-Performance & UI-Abnahme:** Flash-Attention/`--image-min-tokens`
   testen (Qwen3-VL empfiehlt 1024 Bild-Tokens für Grounding), GPU-Fremdlast
   vermeiden; `SWIFFERS.exe` end-to-end mit Chat, Bild, Tool-Freigabe, Diff-Karte,
   Datei-Panel und Verlauf im nativen Fenster prüfen; alte Qwen2.5-Fallback-Dateien
   (~2,77 GB) nach Freigabe löschen.
2. **Echter Korpus (eigenes Modell):** rechtmäßigen deutsch/englischen Korpus
   (50–150 MB) beschaffen, in `data/raw/SOURCES.md` dokumentieren, Tokenizer mit
   Vokabular 4096 trainieren, `model_tiny` mit `config/train_default.json`
   trainieren, Val-Loss/Perplexity und Samples in `PROJECT_STATUS.md` festhalten.
3. **Eigenes Modell verbessern:** KV-Cache in Transformer und Generator ergänzen,
   `core/evaluation/` (Perplexity, Tokens/s, Peak-VRAM), Instruction-Tuning.
4. **Tauri-App (optional):** native C++/WebView2-Hülle ist fertig; nur nach
   ausdrücklicher Freigabe Rust + MSVC installieren und die bestehende Web-UI als
   React/TypeScript-App gegen das FastAPI-Backend bauen.
5. **Git:** Identität setzen und ersten Commit erstellen.

## Spätere Meilensteine (Kurzfassung)

- **Phase 5 (offen):** KV-Cache in Transformer + Generator,
  `core/evaluation/metrics.py` (Perplexity, Laufzeit, Speicher), Evaluationsset.
- **Phase 6 (erledigt):** FastAPI-App mit Pydantic-Schemas, SQLite-Repository,
  SSE-Streaming, `ModelRuntime` mit Lock und Pfad-Sandbox, Web-UI im
  Claude-Code/Codex-Look, Start über `run_app.py`; CORS ist derzeit offen (`*`),
  für Tauri später auf die Tauri-Origin einschränken.
- **Phase 7 (erledigt):** native C++17-Hülle (Win32 + WebView2) startet Backend
  versteckt, bindet laufende 0.4.0-Instanz an oder wählt freien Port und beendet
  eigene Prozesse beim Schließen; Build über `native/build.ps1` (MinGW g++).
  Tauri 2 + React bleibt optionaler späterer Umbau.
- **Phase 8:** Workspace-Sandbox, Vorschlags-/Bestätigungs-Workflow, Diff-Anzeige
  (rot/grün mit Zeilennummern, im Verlauf gespeichert) und Datei-Panel mit Vorschau
  erledigt; Parser für TXT/MD/JSON/PDF/DOCX/Code und Audit-Log offen.
- **Phase 9:** App-Engine liefert Antworten über Open-Weights (Qwen3-VL-4B),
  Tool-Aufrufe per Text-Protokoll; für das eigene Modell fehlen Instruction-Datensatz,
  Chat-Template (`<|user|>`, `<|assistant|>` oder eigene Spezialtokens), SFT,
  Evaluationsset und Vergleich mit Pretraining.
- **Phase 10:** Bild-Upload und Vision in der Web-App erledigt (Qwen3-VL-4B,
  mmproj Q8_0; Testbild korrekt beschrieben in ~9 s); eigener Bild-Encoder,
  Projektor und Bild-Tokens für `core/` offen.
