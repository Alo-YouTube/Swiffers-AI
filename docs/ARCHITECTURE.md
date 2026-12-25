# Technische Gesamtarchitektur – SWIFFERS

Stand: 2026-12-23 · Phase: 1–3 umgesetzt, Phase 4 als Nächstes

## 1. Leitprinzipien

1. **Eigenes Kernmodell:** Keine fremden vortrainierten LLM-Gewichte, keine fremde
   Tokenizer-Bibliothek. Architektur, BPE-Tokenizer, Initialisierung, Training und
   Inferenz entstehen in diesem Repository.
2. **Lokal zuerst:** Alle Komponenten laufen ohne kostenpflichtige APIs und ohne
   Internetverbindung. Das Backend bindet ausschließlich an `127.0.0.1`.
3. **Klein anfangen, messbar wachsen:** Ein 5,9-Mio.-Parameter-Modell passt sicher in
   4 GB VRAM. Skalierung erfolgt erst nach Messung und Datenqualitätsprüfung.
4. **Klare Verträge:** Tokenizer, Modell, Trainingspipeline, Backend und Desktop
   kommunizieren über versionierte, getestete Schnittstellen.
5. **Sicherheit im Backend:** Dateizugriffe laufen über eine Sandbox mit
   Bestätigungspflicht für Überschreiben/Löschen.

## 2. Systemübersicht

```
┌─────────────────────────────────────────────────────────────────────┐
│ desktop/  (Tauri 2 + React + TypeScript, Phase 7)                   │
│  Chat-UI · Verlauf · Einstellungen · Modellstatus · Datei-Upload    │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ HTTP/SSE auf 127.0.0.1
┌───────────────────────────────▼─────────────────────────────────────┐
│ backend/  (FastAPI + Pydantic + SQLite, Phase 6/8)                  │
│  api/ (REST, Streaming) · services/ (Chat, ModelManager, DB)        │
│  file_tools/ (Lesen, Schreiben, Konvertieren, Bestätigungen)        │
└───────────────┬─────────────────────────────────┬───────────────────┘
                │ import                          │ SQLite
┌───────────────▼─────────────────────────────┐  ┌▼───────────────────┐
│ core/  (Python, PyTorch)                    │  │ data/swiffers.db   │
│  tokenizer/  → Byte-BPE (eigene Implement.) │  │ conversations      │
│  model/      → Decoder-Transformer 5,9M     │  │ messages           │
│  training/   → Pipeline, Loop, Checkpoints  │  │ settings           │
│  inference/  → Sampling, Streaming, KV-Cache│  │ file_events        │
│  evaluation/ → Loss/PPL, Benchmarks         │  └────────────────────┘
│  vision/     → geplant (Phase 10)           │
└───────┬─────────────────────────────────────┘
        │ liest/schreibt
┌───────▼─────────────────────────────────────────────────────────────┐
│ data/raw → data/processed → data/tokenized/*.bin                    │
│ checkpoints/  (Modellgewichte, Optimizer-State, Config, Tokenizer)  │
└─────────────────────────────────────────────────────────────────────┘
```

## 3. Komponenten und Verantwortlichkeiten

| Pfad | Verantwortung | Status |
| --- | --- | --- |
| `core/tokenizer/bpe.py` | Byte-Level-BPE, Encode/Decode, Speichern/Laden, Validierung | umgesetzt |
| `core/tokenizer/trainer.py` | Deterministisches inkrementelles BPE-Training | umgesetzt |
| `core/tokenizer/train_tokenizer.py` | CLI zum Trainieren des Tokenizers | umgesetzt |
| `core/model/config.py` | Konfigurierbare `ModelConfig` mit Validierung | umgesetzt |
| `core/model/transformer.py` | Decoder-only-Transformer, Loss, Parametenzählung | umgesetzt |
| `core/training/` | Datenpipeline, Trainingsloop, Checkpoints, AMP | Phase 4 |
| `core/inference/` | Sampling, Generierung, KV-Cache, Streaming | Phase 5 |
| `core/evaluation/` | Validierungs-Loss, Perplexity, Qualitätsmessung | Phase 5/9 |
| `core/vision/` | Multimodale Erweiterung (nur Platzhalter) | Phase 10 |
| `backend/app/api/` | REST-/SSE-Endpunkte | Phase 6 |
| `backend/app/services/` | Chat-Orchestrierung, Modellverwaltung, SQLite | Phase 6 |
| `backend/app/file_tools/` | Dateioperationen mit Sandbox und Bestätigungen | Phase 8 |
| `desktop/` | Tauri-2-App mit React/TypeScript | Phase 7 |
| `scripts/check_env.py` | Reproduzierbarer Umgebungs- und GPU-Check | umgesetzt |
| `config/` | Modell-, Tokenizer- und Trainingskonfigurationen | umgesetzt |
| `tests/` | Automatisierte Tests | 29 Tests, alle grün |
| `docs/` | Architektur, Kompatibilität, Installation, Training | umgesetzt |

## 4. Tokenizer-Vertrag

- **Typ:** Byte-Level-BPE mit Regex-Pre-Tokenisierung.
- **Basisvokabular:** IDs `0..3` = `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`;
  IDs `4..259` = 256 Byte-Tokens (GPT-2-konforme reversible Unicode-Abbildung).
- **Merges:** ab ID 260; `vocab_size == 260 + len(merges)`.
- **Pre-Tokenisierung:** Buchstaben inkl. Umlaute (`äöüß`), englische Kontraktionen,
  Zahlen in 1–3er-Gruppen, Satzzeichen, Zeilenumbrüche, Leerraum. Merges laufen
  nie über Pre-Token-Grenzen.
- **Robustheit:** Durch Byte-Basis gibt es kein OOV; beliebiges UTF-8 (Emoji,
  Kyrillisch, Chinesisch) ist verlustfrei enkodierbar.
- **Sonderzeichen:** `<|...|>`-Tokens werden nur bei `allow_special=True` erkannt.
- **Persistenz:** JSON (`format: swiffers-bpe`, `version: 1`).
- **Produktionsvokabular:** 4096 (`config/tokenizer_default.json`); Demo auf dem
  Beispieldatensatz: 500 Tokens (`data/tokenized/tokenizer_demo.json`), da die
  kleine Demo-Korpusgröße vorzeitig erschöpft ist.

## 5. Modellarchitektur

```
input_ids (B, T)
  → Token-Embedding (V, d) + gelerntes Positions-Embedding (Tmax, d)
  → Dropout
  → N × TransformerBlock:
       x = x + CausalSelfAttention(LayerNorm(x))
       x = x + FeedForward(LayerNorm(x))       # Linear → GELU → Linear
  → LayerNorm
  → lm_head (d → V), Gewichte geteilt mit Token-Embedding
  → Logits (B, T, V) → Cross-Entropy (ignore_index = -100)
```

Designentscheidungen:

- **Pre-Norm + Residual:** stabileres Training ohne Warmup-Zwang.
- **Gelernte Positions-Embeddings:** explizit, einfach, konfigurierbar; `max_seq_len=512`.
- **SDPA (`F.scaled_dot_product_attention`, `is_causal=True`):** nutzt PyTorch-Kernel
  (auf Pascal automatisch Math-Fallback), keine eigene Maskenmatrix nötig.
- **Tied Embeddings:** spart ~1,05 Mio. Parameter und ist bei kleinen Modellen vorteilhaft.
- **Keine Biases** (Standard bei modernen Decodern), LayerNorm mit `eps=1e-5`.
- **Residual-Init:** Ausgabeprojektionen von Attention/MLP mit `init_std/sqrt(2N)`.

### Standardkonfiguration `config/model_tiny.json`

| Parameter | Wert |
| --- | --- |
| `vocab_size` | 4096 |
| `d_model` | 256 |
| `n_layers` | 6 |
| `n_heads` | 4 (Head-Dim 64) |
| `d_ff` | 1024 |
| `max_seq_len` | 512 |
| `dropout` | 0.0 (Pretraining) |
| `tie_weights` | true |
| **Parameter (unique)** | **5.904.896** (5,9 Mio.) |
| Tests-Konfiguration | `config/model_micro.json` (~26k Parameter, CPU-tauglich) |

## 6. Trainings- und Datenpipeline (Soll)

```
data/raw/*.txt ──► Bereinigung (Unicode-NFKC, Whitespace, Steuerzeichen)
               ──► Deduplizierung (exakte + Near-Duplicate-Hash)
               ──► Train/Val-Split (dokumentiert, deterministisch)
               ──► Tokenizer (BPE 4096) ──► data/tokenized/{train,val}.bin
               ──► Trainingsloop (AMP fp16, Gradient Accumulation, Clipping)
               ──► Checkpoints + Metriken ──► core/evaluation
```

- **Pretraining** und **Instruction-Tuning** werden getrennt (eigene Datenpfade,
  eigene Checkpoints, Chat-Template erst in Phase 9).
- Jede Datenquelle wird in `data/raw/SOURCES.md` mit Lizenz und Abrufdatum erfasst.
- Es werden keine fremden Modellgewichte geladen oder initialisiert.

## 7. Backend-Schnittstellen (geplant, Phase 6)

| Methode | Pfad | Zweck |
| --- | --- | --- |
| GET | `/api/health` | Status, Version, Gerät |
| GET | `/api/model/status` | geladenes Modell, Parameter, Kontext, Gerät |
| POST | `/api/model/load` | Checkpoint + Tokenizer laden |
| POST | `/api/model/unload` | Modell entladen, VRAM freigeben |
| GET/POST | `/api/conversations` | Unterhaltungen auflisten/erstellen |
| GET/DELETE | `/api/conversations/{id}` | Verlauf lesen/löschen |
| POST | `/api/chat` | Antwort (SSE-Streaming) erzeugen |
| GET/PUT | `/api/settings` | Einstellungen (Sampling, Pfade) |
| POST | `/api/files/upload` | Datei importieren und analysieren |
| POST | `/api/files/propose-edit` | Änderung vorschlagen |
| POST | `/api/files/apply-edit` | Änderung nach Bestätigung anwenden |

- Streaming über Server-Sent Events (`text/event-stream`), Abbruch über Client-Disconnect.
- Pydantic-Modelle für alle Requests/Responses.
- Modellverwaltung ist zustandsbehaftet und threadsicher (Lock um Laden/Entladen/Inferenz).

## 8. Persistenz (SQLite, geplant)

- `conversations(id, title, created_at, updated_at, model_id, system_prompt)`
- `messages(id, conversation_id, role, content, token_count, created_at, metadata_json)`
- `settings(key, value_json)`
- `file_events(id, path, action, confirmed, created_at)`
- Datenbankdatei lokal unter `data/swiffers.db`; keine Telemetrie.

## 9. Dateiverarbeitung und Sicherheit (Phase 8)

- Backend besitzt eine konfigurierbare Workspace-Wurzel; jeder Pfad wird mit
  `resolve()` normalisiert und auf Containment geprüft (kein `..`-Ausbruch, keine
  Symlink-Flucht).
- Lesen: TXT, MD, JSON, PDF, DOCX, Python, JavaScript, TypeScript.
- Schreiben/Überschreiben/Löschen nur nach expliziter Nutzerbestätigung
  (zweistufig: Vorschlag → Bestätigung → Anwendung); Vorher-Snapshot für Undo.
- Keine Ausführung von generiertem Code durch das Backend.

## 10. Desktop-App (Phase 7)

- Tauri 2 mit React + TypeScript; die UI ist unabhängig vom Modell und spricht
  ausschließlich mit dem lokalen Backend.
- Funktionen: Chat mit Streaming, mehrere Unterhaltungen, Verlauf, Einstellungen,
  Modellstatus, Laden/Entladen, Datei-Upload, Fehleranzeigen, lokale Speicherung.
- Voraussetzungen (noch nicht installiert): Rust-Toolchain, MSVC Build Tools,
  WebView2 (bereits vorhanden, 159.0.4402.78).

## 11. Vision-Erweiterung (Phase 10, nur geplant)

- `core/vision/` bleibt frei von Abhängigkeiten zum Sprachmodell.
- Vorgesehen: eigener Bild-Encoder (Patch-Embedding → Transformer) mit Projektion
  in den Text-Embedding-Raum, Bild-Tokens als Präfix für das Sprachmodell.
- Keine Implementierung in Phase 1–9; Priorität ist das Sprachmodell.

## 12. Qualitätssicherung

- `pytest` mit 29 Tests: Tokenizer-Roundtrips (Deutsch/Englisch/Emoji/Code),
  Determinismus, Persistenz, Fehlerfälle; Modell-Forward, Kausalität, Backward,
  Overfit-Test, Save/Load, Parameterzahl, CUDA-Forward/Backward-Step.
- Jede neue Komponente erhält Tests, Fehlerbehandlung und Doku.
- Keine Testergebnisse ohne tatsächliche Ausführung.
