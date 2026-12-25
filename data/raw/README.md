# Beispieldatensatz (Demo)

Die Datei `sample_corpus.txt` enthält ausschließlich eigene, für dieses Projekt
formulierte Sätze auf Deutsch und Englisch. Sie dient nur dazu, die
Tokenizer-Pipeline und die Trainingsdatenverarbeitung zu testen.

Sie ist **nicht** als ernsthafte Pretraining-Datenquelle gedacht.

## Regeln für echte Trainingsdaten

- Nur rechtmäßig nutzbare Quellen verwenden (z. B. CC0, CC-BY, eigene Texte,
  gemeinfreie Werke, permissiv lizenzierte Korpora).
- Quelle, Lizenz und Abrufdatum pro Datei in `data/raw/SOURCES.md` dokumentieren.
- Keine personenbezogenen Daten, keine urheberrechtlich geschützten Werke ohne
  Erlaubnis, keine Inhalte mit unklarer Lizenz.
- Bereinigung, Deduplizierung und Train/Validation-Split erfolgen in Phase 4
  über die Pipeline in `core/training/`.
