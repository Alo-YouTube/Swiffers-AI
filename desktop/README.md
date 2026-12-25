# Desktop-App (Tauri 2 + React + TypeScript)

Status: **Phase 7 – noch nicht begonnen.** Bis Rust/MSVC verfügbar sind, wird die
App als Web-UI (`desktop/web/index.html`) über `run_app.py` im Edge-App-Fenster
ausgeliefert (FastAPI-Backend auf `127.0.0.1:8765`).

Voraussetzungen, die noch fehlen und nach Freigabe systemweit installiert werden
müssen:

- Rust-Toolchain (`rustc`, `cargo`)
- Visual Studio Build Tools mit C++-Workload (MSVC Linker + Windows SDK)

Vorhanden: Node.js 24.15, npm 11.12.1 (als `npm.cmd` nutzen), WebView2 159.

Geplante Funktionen: Chat mit Streaming, mehrere Unterhaltungen, Verlauf,
Einstellungen, Modellstatus, Modell laden/entladen, Datei-Upload,
Fehleranzeigen, lokale Speicherung. Die App spricht ausschließlich mit dem
lokalen Backend unter `127.0.0.1`.
