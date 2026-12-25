# Datenquellen

Jede Trainingsdatei unter `data/raw/` (außer dieser Dokumentation) muss hier mit
Quelle, Lizenz, Abrufdatum und geplanter Nutzung erfasst werden.

## Erfasste Quellen

| Datei | Quelle / Urheber | Lizenz | Abrufdatum | Nutzung |
| --- | --- | --- | --- | --- |
| `sample_corpus.txt` | Eigene, für dieses Projekt formulierte Sätze (Projektteam) | Projektintern / CC0-kompatibel | 2026-12-23 | Nur Pipeline- und Tokenizer-Demo, **kein** ernsthaftes Pretraining |
| `corpus/de/*.txt`, `corpus/en/*.txt`, `corpus/manifest.json` | 256 Werke von Project Gutenberg (128 Deutsch, 128 Englisch, 90,6 MB), bezogen über `scripts/fetch_corpus.py`; Katalog `https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv`, Texte `https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt` | Gemeinfrei in den USA (Project-Gutenberg-Werke); Project-Gutenberg-Lizenzhinweise in den Dateien bleiben erhalten | 2026-12-24 | Pretraining des eigenen SWIFFERS-Modells (DE/EN); pro Buch URL, Titel, Autor, Größe und SHA-256 im Manifest |

## Regeln

- Keine Inhalte mit unklarer oder restriktiver Lizenz ohne ausdrückliche Erlaubnis.
- Keine personenbezogenen Daten oder vertraulichen Texte.
- Urheberrechtlich geschützte Werke nur, wenn eine rechtmäßige Nutzung
  (z. B. gemeinfrei, explizite Lizenz) dokumentiert ist.
- Große Rohdaten werden nicht in Git eingecheckt (siehe `.gitignore`).
- Nach Möglichkeit Checksumme (SHA-256) und Quell-URL ergänzen.
- `data/raw/corpus/` ist über `.gitignore` von Git ausgeschlossen und wird bei
  Bedarf mit `python scripts/fetch_corpus.py --per-language-mb 40` reproduziert.
