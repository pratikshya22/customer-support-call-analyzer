# Customer Support Call Analyzer

AI-based pipeline for analyzing **Nepali / code-switched customer-support call recordings**.  
Sunway University FYP (CMP6200) — automated transcription, speaker separation, sentiment & risk insights, and a manager-facing dashboard.

This repository is the **end-to-end application**, not only diarization. Speaker diarization (pyannote) is one stage inside a larger analysis system.

---

## What the project does

Given a call audio file (`.wav` / similar), the system:

1. Loads and preprocesses audio (mono, 16 kHz)
2. Separates speakers (agent vs customer)
3. Transcribes speech (Nepali-focused ASR)
4. Scores turn-level and aspect-based sentiment
5. Flags operational **risk** signals (escalation, unresolved issue, policy risk, etc.)
6. Produces a short conversation **summary** and call **outcome**
7. Optionally evaluates against ground truth (DER / WER-style metrics where labels exist)
8. Surfaces everything in a **Streamlit dashboard** (or CLI / JSON report)

**Goal for the final application:** help team leads review support quality without listening to every call — upload or pick a recording, get a unified report, and act on coaching / risk cues.

---

## Project objectives

| # | Objective | How it is delivered |
| --- | --- | --- |
| 1 | Automated call transcription & analysis | `CallAnalyzerPipeline.analyze()` — multi-stage orchestration |
| 2 | Nepali / code-switched transcription & summarisation | IndicConformer / Whisper ASR + summarization module |
| 3 | Unified report (diarization + sentiment + outcome) | HTML/JSON `CallAnalysisReport` + dashboard report view |
| 4 | Evaluation (DER, transcription / summarization / F1) | `call_analyzer/evaluation.py` vs labelled references when available |
| 5 | User-friendly interface for managers | Streamlit `dashboard/app.py` |

---

## Final application design

```
┌─────────────────────┐
│  Streamlit UI       │  ← primary product surface
│  (dashboard/app.py) │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐     optional CLI: run_pipeline.py
│  CallAnalyzerPipeline│
│  (orchestrator.py)  │
└──────────┬──────────┘
           │
     ┌─────┴──────────────────────────────────────────┐
     ▼         ▼          ▼         ▼         ▼       ▼
 Preprocess  Diarize   Transcribe  Sentiment  Risk  Summary
 (audio)   (pyannote) (IndicASR)  (+ ABSA)  (hybrid) (NL)
     │         │          │         │         │       │
     └─────────┴──────────┴─────────┴─────────┴───────┘
                          │
                          ▼
              Unified report (JSON / HTML)
              + optional evaluation metrics
```

### User flow (final app)

1. Open the dashboard → **Analyze Call**
2. Upload a recording or select one from the project dataset
3. Run the pipeline (GPU recommended)
4. Review the **Unified Report**: speakers, transcript, sentiment, risks, summary, outcome
5. Use **Agent Coaching** / history views for follow-up review
6. (Optional) Compare against ground truth on the **Evaluation** page

### Interfaces

| Interface | Entry point | Role |
| --- | --- | --- |
| **Dashboard** (recommended) | `streamlit run dashboard/app.py` | End-user / demo application |
| **CLI** | `python run_pipeline.py path/to/call.wav` | Batch / scripting |
| **Windows helper** | `dashboard\run_dashboard.bat` | One-click local launch |

Reports are written under `outputs/<call_id>/` (transcript, JSON, HTML). That folder is **gitignored** (may contain sensitive call content).

---

## Pipeline stages

| Stage | Module | Role in the product |
| --- | --- | --- |
| 1. Audio input | `call_analyzer/audio_input.py` | Accept call recording |
| 2. Pre-processing | `preprocessing.py` | Mono / resample / normalize for models |
| 3. Diarization | `diarization.py` | Who spoke when (pyannote pipeline) |
| 4. Transcription | `transcription.py` | What was said (IndicConformer / Whisper) |
| 5. Sentiment | `sentiment.py` | Turn polarity + aspect-based sentiment (ABSA) |
| 6. Risk | `risk.py` | Hybrid rules + classifier for escalation / unresolved issues |
| 7. Summarization | `summarization.py` | Compact call narrative |
| 8. Outcome | `outcome.py` | High-level call result for managers |
| 9. Evaluation | `evaluation.py` | Metrics when references exist |
| Report | `output.py` | JSON / HTML packaging |

Model defaults and fine-tuned paths are configured in `config/models.yaml`.

---

## Tech stack (defaults)

| Capability | Baseline / approach |
| --- | --- |
| Diarization | `pyannote/speaker-diarization-community-1` (local fine-tune optional → `models/diarization/`) |
| ASR | AI4Bharat IndicConformer (Nepali) and/or Whisper |
| Sentiment | Multilingual / Nepali checkpoints; ABSA under `models/sentiment/absa/` |
| Risk | Zero-shot or fine-tuned multi-label classifier + rule layer |
| Summarization | Seq2seq / template-assisted Nepali-capable models |
| UI | Streamlit |

Hugging Face access is required for some pyannote weights — set `HF_TOKEN` (never commit tokens).

---

## Repository layout

```
call_analyzer/          # Core pipeline package
dashboard/              # Streamlit final application
config/                 # Model registry & risk rules
notebooks/              # Training / experiment notebooks (ASR, ABSA, risk, …)
models/                 # Small configs / light artifacts (weights gitignored)
scripts/                # Utilities (e.g. ABSA span correction)
run_pipeline.py         # CLI entry
requirements.txt
requirements-pipeline.txt
PIPELINE_README.md      # Extra pipeline notes
```

---

## Quick start

```bash
# 1. Environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-pipeline.txt

# 2. Secrets (local only — never commit)
set HF_TOKEN=hf_your_token_here

# 3. Launch the application
streamlit run dashboard/app.py
```

CLI example:

```bash
python run_pipeline.py path/to/call.wav --output-dir ./outputs --json
```

---

## Training & experiments

Fine-tuning / research notebooks live under `notebooks/`, including:

- Diarization adaptation (pyannote)
- IndicConformer / Whisper ASR
- Aspect-based sentiment (Nepali ABSA)
- Risk detection
- Summarization

See `notebooks/README_FINETUNE.md` for the fine-tune workflow.

Detailed pyannote evaluation / fine-tune methodology (DER protocols, Kaggle traps, split strategy) that previously filled this README is still useful for the **diarization experiment track**; use the dedicated diarization notebooks and notes in that workflow when reproducing DER numbers. The product path above is what the **final application** runs.

---

## Privacy & secrets

- Do **not** commit Hugging Face tokens, `.env` files, or API keys (covered by `.gitignore`).
- Do **not** publish real customer call audio or `outputs/` reports with PII.
- Prefer sample / anonymized audio for demos.

---

## Academic context

**Project:** AI-Based Call Conversation Analyzer  
**Programme:** Sunway University — Final Year Project (CMP6200)  
**Student:** Pratikshya Karki  

For deeper module-level notes, see `PIPELINE_README.md`.
