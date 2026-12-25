# PROJECT_STATUS

Stand: 2026-12-23

## Aktuelle Entwicklungsphase

**Phase 1–6 im Kern abgeschlossen** (Tokenizer, Transformer, Training, Inferenz,
FastAPI-Backend, Web-App). Zusätzlich ist die **App-Engine auf lokale
Open-Weights umgestellt**: llama.cpp (Vulkan) + Qwen3-VL-4B-Instruct mit
Bildverstehen, Bild-Upload und sandboxed Datei-Tools inkl. Freigabe-Workflow.
Die Desktop-Hülle ist als **native C++17-App (Win32 + WebView2)** umgesetzt
(`SWIFFERS.exe`, ohne Tauri/Rust/MSVC); ein späterer Tauri-Umbau bleibt optional
und blockiert. Das eigene Modell bleibt ein **Demo-Modell** (2-KB-Korpus) und kein
allgemeiner Assistent; die frühere Regel „keine fremden Gewichte" wurde auf
Nutzerwunsch für die App-Engine bewusst aufgehoben.

## Abgeschlossene Arbeiten

### Phase 1 – Umgebung und Struktur
- Python 3.14.7 über `py`-Launcher gefunden (nicht neu installiert), venv unter
  `D:\LLM\SWIFFERS\.venv` erstellt.
- Git 2.54, Node 24.15, npm 11.12.1 (`npm.cmd`), VS Code 1.143.1, WebView2 159
  geprüft; Rust/Cargo und MSVC `cl.exe` fehlen.
- GTX 1050 Ti: Compute Capability 6.1 (Pascal), 4 GB, Treiber 582.78.
- PyTorch-Kompatibilität geprüft: **nur cu126** unterstützt Pascal. Installiert:
  `torch 2.12.1+cu126`, `numpy 2.5.5`, `pytest 9.2.0`, `fastapi 0.168.4`,
  `uvicorn 0.58.0`, `pydantic 2.14.4`, `httpx 0.29.0`.
- CUDA verifiziert: `is_available=True`, `sm_61` in Arch-Liste, CUDA-Matmul ok,
  CUDA-Trainingsstep im Test ok.
- Benchmark `model_tiny`: B=8, T=256, FP16: ~0,07 s/Step, ~29k Tokens/s,
  Peak 0,30 GB allokiert / 0,34 GB reserviert (synthetisch).
- Projektstruktur, `git init`, `.gitignore`, `requirements.txt`,
  `backend/requirements.txt`, `pytest.ini`, `scripts/check_env.py` erstellt.
- Dokumentation: Architektur, Kompatibilitätsbericht, Installation, Training,
  Roadmap, Umgebungsbericht (JSON).

### Phase 2 – Tokenizer
- `core/tokenizer/bpe.py`: Byte-Level-BPE, GPT-2-konforme Byte-Unicode-Abbildung,
  Unicode-Pre-Tokenizer (Umlaute, Kontraktionen, Zahlen 1–3er-Gruppen, Satzzeichen),
  Sonder-Tokens `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`, Encode/Decode,
  Batch-Helfer, JSON-Persistenz mit strenger Validierung.
- `core/tokenizer/trainer.py`: deterministisches inkrementelles BPE-Training
  (Heap + betroffene Wörter), `min_frequency`, `max vocab`.
- `core/tokenizer/train_tokenizer.py`: CLI mit Verzeichnis-Scan, `--max-bytes`,
  JSON-Zusammenfassung.
- Demo: `data/tokenized/tokenizer_demo.json` mit 500 Tokens / 240 Merges aus
  `data/raw/sample_corpus.txt` (2.130 Bytes).

### Phase 3 – Transformer
- `core/model/config.py`: `ModelConfig` mit Validierung, JSON-Save/Load.
- `core/model/transformer.py`: Token-Embedding, gelernte Positions-Embeddings,
  Pre-Norm-Blöcke, kausale Multi-Head-Self-Attention über SDPA, GELU-MLP,
  Residual-Verbindungen, LayerNorm, Output-Projektion, Cross-Entropy-Loss,
  `ignore_index=-100`, Parameterzählung, tied Embeddings. **Kein KV-Cache** (noch).
- `config/model_tiny.json`: 5.904.896 Parameter (Ziel 5–15 Mio.).
- `config/model_micro.json` (~26k Parameter) für Tests.
- `config/model_demo.json`: 869.120 Parameter (vocab 500, d_model 128, 4 Layer,
  4 Heads, d_ff 512, max_seq_len 128) für den Demo-Lauf.

### Phase 4 – Training (Kern fertig)
- `core/training/data.py`: Textnormalisierung, Dokument-/Segment-Split,
  exakte Deduplizierung (Normalform + SHA-256), deterministischer Train/Val-Split,
  Tokenisierung in `uint16`-Bins, `meta.json` mit Quellen/Hashes/Statistiken, CLI
  `python -m core.training.data`.
- `core/training/dataset.py`: `TokenDataset` (Memmap) + `random_batch` mit
  fortgesetztem Target (`x[:, 1:] == y[:, :-1]`).
- `core/training/train.py`: `run_training`, `evaluate`, `save_checkpoint`
  (atomar, Format `swiffers-checkpoint-v1`), FP16-AMP + `GradScaler` (nur CUDA),
  Gradient Accumulation, Clip, AdamW mit Weight-Decay-Gruppen, Warmup + Cosine,
  Resume inkl. Optimizer/Scaler/Step, Checkpoint-Rotation, JSON-Summary, CLI
  `python -m core.training.train --config ... [--resume ...] [--max-steps N]`.
- `config/train_default.json` um `data.dtype` und `runtime.keep_last_checkpoints`
  ergänzt; `config/train_demo.json` neu.
- Demo-Lauf: `config/train_demo.json` (seq_len 96, B=8, lr 2e-3, 500 Steps) auf
  `data/tokenized/demo/` (1 Datei, 13 Segmente, 10 Train-/3 Val-Segmente,
  857 Train-Tokens, 149 Val-Tokens, 2.130 Rohbytes). Ergebnis in
  `checkpoints/demo/`: `final.pt` (Step 500, Val-Loss 10,94), `best.pt`,
  `step_000400.pt`, `step_000500.pt`. Train-Loss fiel gegen 0; **Val-Loss stieg
  stark an (Overfitting auf 2 KB)** – erwartbar und dokumentiert.

### Phase 5 – Inferenz (Kern fertig, ohne KV-Cache)
- `core/inference/runtime.py`: `load_checkpoint` (Format-, Vocab- und
  Config-Prüfung, CPU/CUDA), `LoadedModel` mit `info()`, `resolve_device`.
- `core/inference/generator.py`: `GenerationConfig`, `GenerationResult`,
  `stream_generate` (Token-Events + Done-Event), `generate`. Sampling: Greedy,
  Temperatur, Top-k, Top-p, Repetition Penalty, Stop-Tokens, Seed; pad/bos/unk
  werden maskiert; byte-genaues UTF-8-Streaming über `codecs`-IncrementalDecoder.
- Manuell verifiziert mit `checkpoints/demo/final.pt`: deterministische Ausgaben,
  Streaming-Text identisch zu `tokenizer.decode(token_ids)`, Umlaute korrekt.
  Beispiel: Prompt `Frage: Wie viele Einwohner hat Berlin?\nAntwort:` →
  ` Berlin hat etwa 3,9 Millionen Einwohner.`
- Bekannte Schwäche: Generierung berechnet den Kontext bei jedem Token neu
  (kein KV-Cache im Transformer); auf der GTX 1050 Ti ca. 6–25 Tok/s
  (erster Call inkl. Warmup ~5 s).

### Phase 6 – Backend und App (Web-UI + native C++-Hülle)
- `backend/app/schemas.py`: Pydantic-Modelle (`ModelLoadRequest`, `ChatRequest`,
  `ChatMessage`, `GenerationRequest`, KV-Update, Konversations-Requests).
- `backend/app/services/db.py`: `ConversationStore` (SQLite, Default
  `data/swiffers.db` bzw. `SWIFFERS_DB`), Konversationen + Nachrichten inkl. Meta.
- `backend/app/services/runtime.py`: `ModelRuntime` mit `RLock`, Checkpoint-
  Sandbox (nur relative `.pt` unter `checkpoints/`, kein `..`/absoluter Pfad),
  `status`, `load`, `unload`, `try_load_default`, `stream_chat`, Generatorkontext;
  Standardreihenfolge bevorzugt `demo/final.pt`, dann `demo/best.pt`, dann neueste
  `*.pt`.
- Kontext-Handling: `fit_messages_to_context()` kürzt ältere Gesprächsrunden
  automatisch auf das Kontextbudget (mind. 1, höchstens halbe Kontextlänge bleibt
  für die Antwort reserviert); nur wenn die letzte Nutzernachricht allein zu lang
  ist, kommt eine klare deutsche Fehlermeldung. Mehrfach-Chat mit Demo-Modell
  verifiziert (Turn 1 → 96 Tokens, Turn 2 mit langer Historie → `done`).
- `backend/app/main.py`: `create_app(auto_load, device)`, `GET /api/health`,
  `GET /api/model/status`, `POST /api/model/load|unload`, Conversations-CRUD,
  `POST /api/chat` (SSE: `token`, `done`, `error`), `GET /` liefert UI;
  `build_prompt()` erzeugt `System:/Benutzer:/Assistent:`-Zeilen.
- `desktop/web/index.html`: dunkle Single-File-Web-App im Claude-Code/Codex-Look
  (Sidebar mit Verlauf + Löschen, Modellstatus, Laden/Entladen, Empty-State,
  Streaming-Cursor, Stopp-Button, Settings-Modal mit localStorage, Toasts,
  mobile Sidebar, Code-Fence-Darstellung).
- `run_app.py`: startet FastAPI auf `127.0.0.1:8765`, öffnet Edge im App-Fenster
  (`--app=...`), Fallback Browser; Optionen `--port`, `--no-browser`, `--device`.
  Portlogik: belegter Port mit laufendem, versionsgleichem SWIFFERS (0.4.0) →
  Meldung „App laeuft bereits…“, Fenster öffnen, Exit 0; anderer Prozess oder
  veraltete Version → nächster freier Port.
- `native/main.cpp` + `native/build.ps1`: **native C++17-Hülle** (Win32 + WebView2
  SDK 1.0.4402.50, MinGW `g++`, `-mwindows -static`) → `SWIFFERS.exe` +
  `WebView2Loader.dll` im Projektroot. Ablauf: Projektroot über Exe-Ordner finden,
  `/api/health` per WinHTTP prüfen (Service `swiffers-local` + Version `0.4.0`),
  sonst freien Port (Winsock) suchen und `.venv\Scripts\python.exe run_app.py
  --port N --no-browser` versteckt mit `CREATE_NO_WINDOW|CREATE_SUSPENDED` in einem
  Job Object (`KILL_ON_JOB_CLOSE`) starten, stdout/stderr nach `data/logs/app.log`,
  auf Health warten, WebView2-Environment (User-Data `data\webview2`) und Controller
  erzeugen, `http://127.0.0.1:<port>/` laden; Resize folgt dem Fenster. Schließen
  beendet nur selbst gestartete Prozesse; an laufende Instanz wird nur angehängt.
  WebView2Loader.dll wird dynamisch per `LoadLibrary`/`GetProcAddress` geladen.
- `start.bat` bevorzugt `SWIFFERS.exe`, fällt auf `run_app.py` zurück; `.gitignore`
  ignoriert `third_party/`, `native/build/`, `SWIFFERS.exe`, `WebView2Loader.dll`.
- Smoke-Test über echten HTTP-Server (Port 8766, `--no-browser`, Auto-Load):
  Health ok, `checkpoint=checkpoints/demo/final.pt`, `device=cuda`, 869.120 Params;
  Chat-POST lieferte 14 SSE-Events (13 Tokens + done), `finish_reason=eos`,
  Text ` Berlin hat etwa 3,9 Millionen Einwohner.`, HTTP-Zeit 0,33 s.

### Phase 8/10 – Open-Weights-Engine, Datei-Tools, Bilder (integriert)
- Downloads (projektlokal, gitignored): `tools/llama.cpp/` (Vulkan-Build b13660),
  aktuell `models/Qwen3VL-4B-Instruct-Q4_K_M.gguf` (2.497.281.664 Bytes, SHA-256
  `66358cb1…30a0a`) und `models/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf`
  (453.974.304 Bytes, SHA-256 `30ba2c7d…6bd06d`), beide von
  `Qwen/Qwen3-VL-4B-Instruct-GGUF` (Apache-2.0), Hashes verifiziert.
  Die früheren Qwen2.5-VL-3B-Dateien (1.929.901.056 + 844.757.728 Bytes) liegen
  noch als Fallback in `models/`, werden aber nicht mehr von `config/engine.json`
  verwendet und können später gelöscht werden.
- `config/engine.json`: Port 8090, Kontext 4096, `gpu_layers` 36, `parallel` 1,
  6 Threads, Workspace `workspace`, Uploads `data/uploads`, Log
  `data/logs/llama-server.log`; `model`/`mmproj`/`model_name` auf Qwen3-VL-4B
  umgestellt.
- `backend/app/services/llm_engine.py`: `LlamaEngine` startet/stoppt
  `llama-server.exe` als Subprozess, Health-Polling, Status (`state`:
  `stopped|starting|ready|error`), Streaming über `/v1/chat/completions`,
  Bild-Content-Parts für die letzte Nutzernachricht, Kontextkürzung (10.000 Zeichen).
  Tool-Protokoll per Text (`<tool_call>{...}</tool_call>`), bewusst unabhängig von
  Template-Tools; max. 5 Runden; Tool-Ergebnisse als `TOOL_RESULT (...)`-Nachricht.
  Systemprompt: Tools nur bei ausdrücklicher Datei-/Ordneranfrage, normale Fragen
  und Bildbeschreibungen direkt beantworten; nach Ablehnung ursprüngliche Anfrage
  ohne Tool beantworten. `start()` prüft vor dem Spawn, ob der Port bereits von
  einem anderen Server belegt ist (klare Fehlermeldung statt falschem „ready“).
- `backend/app/services/workspace.py`: Sandbox-`Workspace` (`..` und Symlink-Flucht
  verboten; absolute Pfade nur innerhalb des Workspace erlaubt; führendes
  `workspace/`, Anführungszeichen/Backticks werden toleriert); Tools `list_files`,
  `read_file`, `write_file`, `replace_in_file`, `delete_file`; Limits 200 KB lesen
  (liest höchstens 200 KB + 1 Byte, nie die ganze Datei), 1 MB schreiben (atomar
  über Temp-Datei + `os.replace`), 500 Zeilen, 200 Listeneinträge; Binärdateien
  werden beim Lesen abgelehnt; `write_file` verlangt `content`,
  `replace_in_file` akzeptiert `old`/`old_text`/`search` und
  `new`/`new_text`/`replacement`; deutsche Fehlermeldungen für das Modell.
  Jede schreibende Aktion setzt `Workspace.last_change` mit einem strukturierten
  Diff (`path`, `action` `created|updated|replaced|deleted`, `summary`, `added`,
  `removed`, `diff`-Zeilen `add|del|ctx|gap`, `truncated`; max. 300 Diff-Zeilen,
  Kontext 3 Zeilen, Zeilen auf 2000 Zeichen gekürzt). Zusätzlich `list_tree()`
  (flacher Baum mit `depth`/`size`/`type`, max. 200 Einträge) und `preview_file()`
  (Textvorschau max. 50 KB, Binärschutz) für das UI-Panel.
- `backend/app/services/approvals.py`: `ApprovalRegistry` (create/wait/resolve,
  Timeout 180 s).
- `backend/app/main.py`: Modus-Weiche `llama` (Default) vs. `swiffers` (Legacy,
  `create_app(runtime=...)`); Lifespan startet Engine nicht-blockierend; neue
  Endpunkte `POST /api/tools/approval`, `GET /api/uploads/{name}`,
  `GET /api/workspace/tree`, `GET /api/workspace/file?path=...`;
  `ChatRequest.images` (max. 4 data-URLs), Defaults 512 Tokens / 0.7 Temperatur;
  `save_uploaded_images()` prüft data-URL, Größe (8 MB), Magic Bytes und speichert
  PNG/JPEG/WebP; Chat speichert Bilder/Tool-Namen/tool_events (inkl. Diff) in
  Nachrichten-Meta.
- SSE-Events im llama-Modus: `token`, `tool` (mit `call_id` und bei Dateiänderungen
  `change` mit Diff), `approval_request`, `done`, `error`.
- Web-UI (`desktop/web/index.html`): Status-Polling/Start/Stop, Bild-Anhang mit
  Vorschau, Anzeige gespeicherter Bilder, Tool-Blöcke mit aufklappbarer Diff-Karte
  (Datei, Zusammenfassung, +/−, Zeilennummern, rot/grün; auch nach Neuladen aus
  `meta.tool_events`), Freigabe-Karte mit „Erlauben/Ablehnen", Workspace-Panel
  rechts (Datei-Baum, Vorschau, Aktualisieren, ein-/ausblendbar), Kopieren-Button
  an Code-Blöcken, Settings-Defaults 512/0.7, Meta mit Tool-Namen.
- Echte Engine-Tests (manuell, Qwen2.5-VL-3B): Text „2+2" → korrekt;
  `write_file`-Turn mit `approval_request` → Freigabe → Datei erstellt (432 Prompt-
  Tokens, 111,8 s unter hoher Fremd-GPU-Last); `read_file` mit `workspace/`-Präfix
  lieferte zunächst Fehler, toleranter Pfad-Fix + Tests ergänzt; Vision korrekt,
  64,7 s für 50 Tokens.
- Echte Engine-Tests (manuell, Qwen3-VL-4B, GPU frei): Start 5,9–7,4 s; Text „OK"
  3,6 s; `write_file` mit Freigabe 6,5 s (494 Prompt-Tokens, 27 Completion-Tokens,
  Datei korrekt erstellt); `read_file` mit `workspace/`-Präfix 6,7 s (Inhalt korrekt
  wiedergegeben); Bildbeschreibung 9,3 s (618 Prompt-Tokens, 63 Completion-Tokens):
  „blauer Quadrat links, roter Kreis rechts, Text SWIFFERS 42 in schwarzer Schrift".
  Vor der Prompt-Regel „Tools nur bei Dateiaufragen“ rief das Modell bei der
  Bildfrage ungefragt `write_file` auf (Freigabe abgelehnt); danach direkt korrekt.
- Per-Chat-Projektordner (24.12.): `conversations.workspace` in SQLite
  (automatische Migration bestehender DBs), `POST /api/conversations` nimmt
  `workspace` an, `POST /api/workspace/set` speichert pro `conversation_id`
  (leerer Pfad setzt auf `workspace/` zurück), `GET /api/workspace|tree|file`
  mit `conversation_id` aktivieren den Ordner des Chats; der Chat setzt den
  Arbeitsordner vor der Tool-Ausführung. `LlamaEngine.set_workspace` unterstützt
  jetzt auch Ordner außerhalb des Projektroots (Label = absoluter Pfad) und
  `None` setzt auf den konfigurierten Standard-Workspace zurück. Web-UI zeigt
  den Ordner pro Verlaufseintrag und als Projekt-Button oben rechts; „Ordner
  wählen“ gilt für den aktiven Chat. `run_command` (Shell-Befehle im
  gewählten Ordner, Freigabe erforderlich) ist im UI-Freigabe-Dialog und
  Beispiel-Chip sichtbar.
- Echter Tool-Test mit Diff (Qwen3-VL-4B, 23.12.): `replace_in_file` in `demo.py`
  (`alt` → `neu`) mit Freigabe in 7,3 s; Event lieferte `change` mit
  `summary "1 Ersetzung(en) · +1 / -1 Zeile(n)"` und Diff-Zeilen
  `ctx "def hallo():"`, `del "    print('alt')"`, `add "    print('neu')"`;
  Datei danach korrekt, Testdatei entfernt.
- Bekannte Performance: Qwen3-VL-4B ist im Leerlauf deutlich flotter als zuvor
  gemessen; hohe Fremd-GPU-Last (beobachtet: 95 % Auslastung, 3,7 GB belegt) drückt
  die Engine auf ~0,3–2 Tok/s und kann den Start verhindern. Läuft noch ein
  fremder `llama-server` auf Port 8090, meldet die Engine jetzt einen Port-Konflikt.

### Qualitätssicherung
- `pytest`: **116 Tests bestanden, 1 übersprungen** (Symlink-Test unter Windows;
  Tokenizer, Modell, Training, Inferenz, Legacy-API, Workspace-Sandbox inkl.
  Diff-Erstellung, Baum/Vorschau, ApprovalRegistry, `parse_tool_call`,
  Engine-Helfer, Port-Konflikt-Prüfung, Bildvalidierung, llama-Chat-Zweig mit
  Fake-Engine inkl. Persistenz von `tool_events`, Workspace-API, Tool-Loop mit
  Fake-Stream: `write_file` mit Freigabe + Diff, abgelehntes `delete_file`,
  `read_file` ohne Freigabe, `run_command` mit Freigabe, Per-Chat-Projektordner
  inkl. DB-Migration).
- Testdateien: `tests/test_training.py`, `tests/test_inference.py`,
  `tests/test_api.py`, `tests/test_workspace.py`, `tests/test_engine.py`;
  `tests/conftest.py` um `base_tokenizer`-Fixture ergänzt.
- `scripts/check_env.py --json docs/environment_report.json` erfolgreich.
- Native Hülle (manuell, 23.12.): `native\build.ps1` baut `SWIFFERS.exe` (858 KB)
  + `WebView2Loader.dll`; Exe mit belegtem Port 8765 (alte 0.3.0) wählte 8766,
  startete Backend + Qwen3-VL-4B (`state=ready`) und öffnete Fenster „SWIFFERS“;
  Schließen beendete Backend + llama-server. Mit freiem 8765 startete die Exe
  Backend (Version 0.4.0, Log `data/logs/app.log`) und Fenster; an laufende
  0.4.0-Instanz angehängt: Schließen ließ Backend + llama-server weiterlaufen.
  Eigene Instanz auf `--port 8790` beim Schließen sauber beendet.

## Offene Aufgaben (nächste Schritte)

1. **Engine-Performance:** GPU-Last durch Hintergrund-Apps prüfen; Flash-Attention
   (`-fa`) und Vision-Tokens (`--image-min-tokens`) testen; Systemprompt ggf. weiter
   verkürzen, um Prompt-Eval zu senken.
2. **Echte UI-Abnahme:** `SWIFFERS.exe` starten und Chat, Bild-Upload,
   Tool-Freigabe („Erstelle notiz.txt …"), Diff-Anzeige, Projektordner pro Chat
   (Ordner wählen + Verlauf wechseln), Befehl `run_command` mit Freigabe,
   Workspace-Panel und Verlauf im nativen Fenster end-to-end prüfen.
3. **Optionaler Feinschliff UI:** Fehlermeldung bei `state="error"` mit Log-Hinweis
   anzeigen (teilweise vorhanden), Tastaturkürzel/Tab-Reihenfolge für Anhang prüfen,
   Diff-Ansicht für sehr große Dateien/Umbenennungen optimieren.
4. **Eigenes Modell (Forschung):** echter Korpus (50–150 MB), Tokenizer 4096,
   `model_tiny` trainieren, KV-Cache, Evaluation, Instruction-Tuning.
5. **Tauri-App (optional, Phase 7):** native C++/WebView2-Hülle ist fertig; nur
   falls gewünscht, nach Freigabe Rust + MSVC installieren und React/TypeScript-UI
   gegen das bestehende FastAPI-Backend bauen.
6. **Git:** Identität setzen und ersten Commit erstellen (`user.name`/`user.email`
   fehlen).

## Bekannte Fehler / Einschränkungen

- **Eigenes Demo-Modell ist kein Assistent:** 869k Parameter, 2 KB Trainingskorpus,
  starkes Overfitting (Val-Loss 10,94 bei Step 500). Es reproduziert Demo-/Frage-
  Antwort-Phrasen, halluziniert sonst aber. `best.pt` ist ein früher Checkpoint;
  Standard ist deshalb `final.pt`. Die App nutzt standardmäßig die llama.cpp-Engine.
- **Engine-Performance schwankt stark:** auf der GTX 1050 Ti im Leerlauf ~12,5 Tok/s
  Text, unter Fremd-GPU-Last (beobachtet: 95 % Auslastung durch anderen Prozess)
  nur ~0,7–2,7 Tok/s; Vision ~65 s für 50 Tokens mit `--image-min-tokens 1024`;
  erstes Turn mit langem Systemprompt ~30 s. Kein KV-Cache-Problem der alten Engine,
  sondern Modellgeschwindigkeit auf Pascal-Vulkan.
- **Tool-Protokoll ist textbasiert:** bewusst `<tool_call>`-JSON statt nativer
  Template-Tools (funktioniert mit beiden Qwen-Generationen). Modell kann
  `workspace/` voranstellen (wird toleriert), absolute Pfade im Workspace nutzen
  (erlaubt) oder Pfade falsch schreiben; max. 5 Tool-Runden, Freigabe-Timeout 180 s.
  Ohne die Regel „nur bei Dateiaufragen“ neigte das Modell zu ungefragten
  Schreibvorgängen; Regel und Ablehnungs-Hinweis sind entsprechend geschärft.
- **Bilder nur aktuelle Nachricht:** gespeicherte Bilder älterer Nachrichten werden
  angezeigt, aber nicht erneut ans Modell geschickt (bewusst, Kontextlimit).
- **Rust/Cargo und MSVC fehlen:** ein Tauri-Umbau ist blockiert, aber nicht mehr
  nötig – die native C++/WebView2-Hülle (`SWIFFERS.exe`) ist fertig; Systeminstallation
  nur nach Freigabe.
- **Git-Identität fehlt:** `git init` erfolgt, aber noch kein Commit möglich.
- **PowerShell blockiert `npm.ps1`:** `npm.cmd` verwenden; ExecutionPolicy wurde
  nicht verändert.
- **C: nur ~28 GB frei:** venv/Pip-Cache/Projekt auf D:; Cache in
  `D:\LLM\.cache\pip`. Modelle/Binaries liegen projektlokal (gitignored):
  aktives Qwen3-VL-4B + mmproj ~2,95 GB, alte Qwen2.5-Fallback-Dateien ~2,77 GB.
- **BF16:** `is_bf16_supported()` meldet True, aber Pascal hat keine nativen
  BF16-Kerne; Standard bleibt FP16 + GradScaler (nur CUDA).
- **TestClient-Warnung:** Starlette empfiehlt `httpx2`; Tests laufen mit `httpx`
  und geben nur eine DeprecationWarning aus.
- **Datenlage:** nur eigener Demo-Korpus (2 KB); `.bin`/Checkpoints sind gitignored.
- **Kein CUDA Toolkit installiert:** für PyTorch-Wheels nicht nötig.
- **Phase 8/10 teilweise offen:** Datei-Tools/Sandbox und Bild-Upload sind für den
  Alltag integriert; PDF/DOCX-Import, Audit-Log und eigene Vision fehlen weiterhin.
- **Hinweis zur Regeländerung:** „keine fremden Gewichte" gilt nur noch für das
  eigene Forschungsmodell; die App-Engine nutzt bewusst lokale Open-Weights
  (Qwen3-VL-4B, Apache-2.0).

## Verifizierte Befehle

```powershell
cd D:\LLM\SWIFFERS
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\check_env.py --json docs\environment_report.json
.\.venv\Scripts\python.exe -m core.tokenizer.train_tokenizer --input data\raw\sample_corpus.txt --output data\tokenized\tokenizer_demo.json --vocab-size 512 --min-frequency 2
.\.venv\Scripts\python.exe -m core.training.data --tokenizer data\tokenized\tokenizer_demo.json --input data\raw\sample_corpus.txt --output data\tokenized\demo --val-ratio 0.2
.\.venv\Scripts\python.exe -m core.training.train --config config\train_demo.json
.\.venv\Scripts\python.exe run_app.py --port 8765 --no-browser
```

## Nächste Schritte (kompakt)

1. Echten Korpus besorgen und dokumentieren; Tokenizer 4096 trainieren.
2. `model_tiny` mit `train_default.json` trainieren, Val-Loss und Samples festhalten.
3. KV-Cache in Transformer und Generator einbauen und Geschwindigkeit messen.
4. Danach Instruction-Tuning; Tauri-Umbau optional (Freigabe für Rust/MSVC vorausgesetzt).
