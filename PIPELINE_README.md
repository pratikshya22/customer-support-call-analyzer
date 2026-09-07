# Call Conversation Analyzer — End-to-End Pipeline

Modular Python pipeline implementing the architecture from the FYP interim report
(Section 4.1), covering **all five project objectives**.

## Objectives Coverage

| # | Objective | Implementation |
| --- | --- | --- |
| 1 | Automated call transcription and analysis | `CallAnalyzerPipeline.analyze()` — full 9-stage automation |
| 2 | Nepali-English transcription & summarisation | Whisper (multilingual) + BART/template summarizer |
| 3 | Unified report (diarisation + sentiment + outcome) | `CallAnalysisReport` + HTML/JSON + dashboard |
| 4 | Evaluation (WER, DER, ROUGE, F1) | `call_analyzer/evaluation.py` vs `json _gt/` + `ground_truth/` |
| 5 | User-friendly dashboard | `dashboard/app.py` (Streamlit) |

## Architecture

```
Audio Input → Pre-processing → Diarization → Transcription → Sentiment
     → Risk Detection → Summarization → Call Outcome → Evaluation → Dashboard
```

## Fine-Tuning Notebooks

| Notebook | Baseline | Output path |
| --- | --- | --- |
| `notebooks/01_diarization_finetune.ipynb` | pyannote community-1 | `models/diarization/` |
| `notebooks/02_transcription_whisper_finetune.ipynb` | openai/whisper-small (LoRA) | `models/transcription/whisper-finetuned/` |
| `notebooks/03_transcription_indicconformer_finetune.ipynb` | ai4bharat IndicConformer | `models/transcription/indicconformer/` |
| `notebooks/04_sentiment_finetune.ipynb` | xlm-roberta-base | `models/sentiment/` |
| `notebooks/05_risk_detection_finetune.ipynb` | mdeberta-v3-base (multi-label) | `models/risk/` |
| `notebooks/06_summarization_finetune.ipynb` | google/mt5-small | `models/summarization/` |

Full diarization training: `pyannote_community1_finetune.ipynb` (project root).

Regenerate all notebooks: `python notebooks/build_all_notebooks.py`

## Quick Start

```bash
# Install
pip install -r requirements.txt -r requirements-pipeline.txt

# Set Hugging Face token (required for diarization)
set HF_TOKEN=your_token_here

# Launch dashboard (recommended for end-to-end testing)
streamlit run dashboard/app.py

# Or run CLI
python run_pipeline.py path/to/call.wav
```

## Dashboard

The Streamlit dashboard (`dashboard/app.py`) provides:

- **Overview** — objectives, dataset stats, architecture
- **Analyze Call** — upload audio or pick from project dataset, run full pipeline
- **Unified Report** — transcript, sentiment, risk, outcome (Objective 3)
- **Evaluation** — WER, DER, ROUGE, F1 metrics (Objective 4)
- **Agent Coaching** — manager-facing recommendations (Objective 5)
- **History** — browse and reload past analyses

```bash
streamlit run dashboard/app.py
# or on Windows:
dashboard\run_dashboard.bat
```

## CLI

```bash
python run_pipeline.py call.wav --output-dir ./outputs --json
```

## API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

## Project Structure

```
call_analyzer/
  audio_input.py       # Stage 1 — Objective 1
  preprocessing.py     # Stage 2
  diarization.py       # Stage 3
  transcription.py     # Stage 4 — Objective 2
  sentiment.py         # Stage 5
  risk.py              # Stage 6
  summarization.py     # Stage 7 — Objective 2
  outcome.py           # Stage 8 — Objective 3 (call outcome)
  evaluation.py        # Stage 9 — Objective 4
  output.py            # Report generation
  orchestrator.py      # End-to-end coordinator
  data_discovery.py    # Dataset / ground truth discovery
dashboard/
  app.py               # Objective 5 — Streamlit dashboard
config/
  risk_rules.yaml
run_pipeline.py
api/app.py
```
