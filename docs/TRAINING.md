# Realistische Trainingskonfiguration für 4 GB VRAM

Stand: 2026-12-23 · Hardware: GTX 1050 Ti (4 GB, Pascal sm_61), Xeon W-1250P, 32 GB RAM

## 1. Gemessene Ausgangswerte

Benchmark mit `config/model_tiny.json` (5.904.896 Parameter), zufällige Daten,
FP16-Autocast + `GradScaler`, AdamW, `batch_size=8`, `seq_len=256`:

| Messwert | Ergebnis |
| --- | --- |
| Zeit pro Step (Forward + Backward + Optimizer) | ca. 0,07 s |
| Durchsatz | ca. 29.000 Tokens/s |
| Peak VRAM allokiert | 0,30 GB |
| Peak VRAM reserviert | 0,34 GB |
| Freier VRAM vor Start | ca. 3,2 GB |

Der Benchmark wiederholt denselben Batch und enthält kein Laden, keine
Evaluation und keine Checkpoints. Reale Läufe sind langsamer; die Werte zeigen
aber klar, dass das Standardmodell mit großem Puffer in 4 GB VRAM passt.

## 2. Empfohlene Standardkonfiguration

`config/train_default.json` + `config/model_tiny.json`:

| Einstellung | Wert | Begründung |
| --- | --- | --- |
| Parameter | 5,90 Mio. | im Zielkorridor 5–15 Mio., sicher in 4 GB |
| `seq_len` | 256 | Kontext 512 möglich, aber 256 spart Zeit/VRAM in Phase 1 |
| `batch_size` (pro Mikro-Step) | 8 | gemessen ~0,34 GB reserviert |
| `grad_accum_steps` | 4 | effektive Batch = 32 Sequenzen = 8.192 Tokens/Step |
| Präzision | FP16 + GradScaler | auf Pascal verifiziert; BF16 nicht nativ |
| Optimizer | AdamW, `lr=3e-4`, `min_lr=3e-5` | Standard für kleine Decoder |
| Betas | (0,9, 0,95) | üblich für Sprachmodelle |
| Weight Decay | 0,1 | nur auf 2D-Gewichte (Matrix/Tensor ≥ 2 Dim.) |
| Grad Clip | 1,0 | Stabilität |
| Warmup | 200 Steps | linear, danach Cosine Decay |
| Max Steps | 5.000 | ≈ 41 Mio. Tokens erster Lauf |
| Log-Intervall | 20 Steps | Fortschritt sichtbar |
| Eval-Intervall | 250 Steps, 20 Batches | fester Validierungs-Split |
| Checkpoint-Intervall | 500 Steps + bester Val-Loss | nie mehr als 500 Steps verlieren |
| Seeds | 1337 (Python/NumPy/PyTorch/CUDA) | Reproduzierbarkeit |
| `num_workers` | 0 | Windows + kleine Daten, vermeidet Multiprocessing-Probleme |

**Lernrate-Skalierung:** Bei Änderung der effektiven Batchgröße `lr` proportional
anpassen (Startpunkt: `lr ≈ 3e-4` bei 8k Tokens/Step).

## 3. Speicherbedarf (Modell)

| Posten | Größe |
| --- | --- |
| Parameter (FP32) | 5,9 Mio. × 4 B ≈ 23,6 MB |
| Gradienten (FP32) | ≈ 23,6 MB |
| AdamW-Zustände (m, v, FP32) | ≈ 47,2 MB |
| FP16-Master-/Autocast-Kopien | ≈ 12 MB |
| Aktivierungen (B=8, T=256) | gemessen ≤ 0,34 GB gesamt reserviert |
| **Summe** | **deutlich unter 1 GB – reichlich Reserve** |

Die Aktivierungen wachsen linear mit `batch_size × seq_len`. Falls durch
Desktop-Anwendungen weniger VRAM frei ist:

1. `batch_size` auf 4 halbieren, `grad_accum_steps` auf 8 verdoppeln
   (identische effektive Batch, halber Aktivierungsspeicher).
2. Danach `seq_len` auf 128 reduzieren.
3. Notfall: `device="cpu"` (funktioniert, aber deutlich langsamer).

## 4. Datenbedarf

- Zielvokabular 4096; dafür mehr als ein paar hunderttausend Zeichen
  Trainingskorpus nötig (Demo-Korpus erreicht nur 500 Tokens).
- Erster ernsthafter Korpus: **50–150 MB** bereinigter deutscher/englischer Text
  aus rechtlich einwandfreien Quellen.
- 41 Mio. Tokens ≈ 1 Lauf mit 5.000 Steps; das entspricht bei ~3–4 Zeichen/Token
  grob 120–160 MB Rohtext. Compute-optimal (Chinchilla ~20 Tokens/Parameter)
  wären ~118 Mio. Tokens – realistisch in mehreren Läufen/Resumes.
- Qualitätserwartung: Ein 5,9-Mio.-Modell lernt Rechtschreibung, häufige Phrasen
  und einfache Satzstrukturen, ist aber **kein** konkurrenzfähiger Chat-Assistent.
  Es ist die technische Basis, um Pipeline, Skalierung und Instruction-Tuning zu
  validieren. Ehrliche Kommunikation dieser Grenzen gehört zum Projekt.

## 5. Skalierungsoption (weiterhin 4 GB-tauglich)

`d_model=320, n_layers=8, n_heads=5, d_ff=1280, max_seq_len=512, vocab_size=4096`
ergibt ca. **11,3 Mio.** Parameter (Emb 1,31 M + Pos 0,16 M + 8 × 1,23 M).
VRAM-Bedarf wächst moderat; Aktivierungen bei B=8/T=256 ca. verdoppelt, weiterhin
klar unter 4 GB. Erst nach stabilem Baseline-Lauf einsetzen.

## 6. Numerische Stabilität auf Pascal

- FP16-Autocast nur für Forward/Backward; Loss und Gradient-Skalierung in FP32.
- `scaler.unscale_(optimizer)` vor `clip_grad_norm_`.
- Bei `inf`/`nan`-Loss: Step überspringen, `GradScaler` regelt den Scale-Faktor;
  zusätzlich Loss-Guard und klare Logs.
- BF16 nicht als Standard (keine nativen BF16-Kerne auf sm_61), obwohl der
  Build BF16-Operationen akzeptiert.
- Kein `torch.compile`/Triton auf Windows/Pascal – unnötig und risikoreich.

## 7. Checkpoint-Strategie (Phase 4)

- Inhalt: `model`, `optimizer`, `scaler`, `step`, `config`, `model_config`,
  `tokenizer_path`, `val_loss`, RNG-Zustände.
- Atomar schreiben (Temp-Datei + `os.replace`), damit Abstürze keine Checkpoints
  zerstören.
- Aufbewahrung: letzte 3 Steps + `best.pt` + `final.pt`; alte Checkpoints
  optional rotieren.
- Resume muss exakt an Step, LR-Scheduler und Scaler anknüpfen.

## 8. Evaluation und Abbruchkriterien

- Fester Validierungs-Split (nie im Training), Metriken: Val-Loss, Perplexity
  (`exp(loss)`), Tokens/s, Peak-VRAM.
- Zusätzlich qualitative Stichproben (Greedy + Top-p) auf Deutsch und Englisch.
- Overfit-Smoke-Test auf einem Mini-Batch muss fallen (in `tests/test_model.py`
  bereits auf CPU verifiziert).
- Lauf abbrechen/neu starten bei: divergierendem Loss, `nan` über mehrere Steps,
  Val-Loss steigt deutlich (Overfitting), Datenleck zwischen Train/Val.

## 9. Demo-Lauf (2026-12-23, nur Funktionstest)

Konfiguration `config/train_demo.json` + `config/model_demo.json` (869.120 Parameter,
vocab 500, d_model 128, 4 Layer, max_seq_len 128), Daten `data/tokenized/demo/`
aus `data/raw/sample_corpus.txt` (2.130 Bytes, 13 Segmente, 10/3 Train/Val,
857/149 Tokens, `val_ratio=0.2`). Training: `seq_len=96`, `batch_size=8`,
`grad_accum_steps=1`, `lr=2e-3`, `max_steps=500`, CUDA FP16.

| Messwert | Ergebnis |
| --- | --- |
| Train-Loss | fiel gegen ~0,03 (Korpus wird auswendig gelernt) |
| Val-Loss | stieg auf **10,94** bei Step 500 (starkes Overfitting) |
| Checkpoints | `checkpoints/demo/final.pt` (Step 500), `best.pt`, `step_000400.pt`, `step_000500.pt` |
| Generierung | Prompt `Frage: Wie viele Einwohner hat Berlin?\nAntwort:` → ` Berlin hat etwa 3,9 Millionen Einwohner.`; andere Prompts liefern Demo-Fragmente |
| Tempo (Inferenz) | ca. 6–25 Tok/s ohne KV-Cache, erster Call inkl. Warmup ~5 s |

**Einordnung:** Der Lauf belegt, dass Datenpipeline, Trainingsloop, Checkpoints,
Resume und Sammlung funktionieren. Das Modell ist wegen der 2-KB-Datenmenge
überfit und **kein allgemeiner Assistent**; `best.pt` ist ein früher Checkpoint,
deshalb lädt die App standardmäßig `final.pt`. Nächster sinnvoller Schritt ist
ein rechtmäßiger Korpus (50–150 MB) und ein Lauf mit `config/train_default.json`.
