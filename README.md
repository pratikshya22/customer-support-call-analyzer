# AI-Based Call Conversation Analyzer

**CMP6200 / DIG6200 — Individual Undergraduate Project (Final Year Project)**  
**Author:** Pratikshya Karki (`23189637`) · **Supervisor:** Rupak Koirala · **Institution:** Birmingham City University / Sunway

---

## What the Project Does

Contact centres typically audit only a small fraction (~2–5%) of recorded calls manually, leaving unresolved complaints, weak call handling, and recurring service faults unseen. In Nepal, recorded customer-support calls are particularly challenging to review because speakers mix Nepali and English (code-switching) over noisy telephone lines, and calls rarely have transcripts or summaries.

This project is a **local-first, decision-support prototype** that turns a single recorded customer-service call into a structured review report for a human supervisor. Given an uploaded audio recording, the system:

1. **Separates speakers** across the timeline (diarization) and segments speech around natural pauses.
2. **Transcribes** each segment into Nepali script.
3. **Extracts service aspects** discussed in the conversation and classifies each aspect's **sentiment polarity** (`positive`, `negative`, or `neutral`).
4. **Assigns an inspectable call-level risk level** (`low`, `medium`, or `high`) based on negative service aspects raised by the customer.
5. **Generates a concise Nepali summary paragraph** capturing the issue, agent response, and outcome.
6. **Presents everything in a unified Streamlit dashboard** (and JSON/HTML report) alongside optional reference-based evaluation metrics.

> **Design Principle:** The system is built as a **human-in-the-loop decision-support tool**, not an automated system for judging or penalizing support staff. Every aspect label and risk level is displayed directly beside the source transcript turn so a supervisor can inspect and verify it.

---

## How the Project Was Approached

### 1. Modular Pipeline Architecture

Rather than using a single end-to-end black-box model—which would hide where errors originate—the system was structured as a **sequential, single-direction modular pipeline**. Each stage consumes a well-defined input and produces a structured output, allowing individual stages to be tested, replaced, and diagnosed independently.

Because the demonstration target was an **8 GB RAM CPU-only machine** (with training performed on GPU), the orchestrator explicitly unloads speech and sentiment weights from memory before loading the summarization model.

```
Recorded Audio File
  │
  ▼
Preprocessing ──► Speaker Diarization ──► Nepali ASR Transcription
  │                                              │
  │                      ┌───────────────────────┴───────────────────────┐
  │                      ▼                                               ▼
  │         Aspect-Based Sentiment (ABSA)                    Nepali Summarization
  │         (Span Tagging → Polarity Scoring)                (Fine-tuned mBART-50)
  │                      │                                               │
  │                      ▼                                               │
  │            Rule-Based Risk Level                                     │
  │         (Customer Negative Aspect Count)                             │
  │                      └───────────────────────┬───────────────────────┘
  │                                              ▼
  └────────────────────────────────────► Unified Report & Supervisor Dashboard
```

### 2. Stage-by-Stage Methodology & Design Choices

- **Audio Preprocessing:** Recordings are converted to mono at 16 kHz, peak-normalized, gated against an opening noise-floor estimate, and analyzed with energy-based voice activity detection (VAD) without stripping samples needed by diarization.
- **Speaker Diarization & Pause Rule:** Built on `pyannote/speaker-diarization-community-1`, keeping the pretrained speaker embedding and VBx clustering stack while **fine-tuning only the segmentation network** on ~100 annotated provider call recordings. A signal-level pause rule then joins same-speaker gaps under `0.15 s`, splits long turns on pauses `≥ 0.35 s`, and discards fragments under `0.25 s` so transcripts match natural conversational turns.
- **Nepali / Code-Switched Transcription:** Uses `bodhan-ai/indic-transcribe-core` locked to Nepali (`ne`) to decode each pause-level segment. Whisper was trialed during development but produced unusable Nepali text on noisy telephone recordings, so Indic-Transcribe-core was selected as the fixed recogniser.
- **Aspect-Based Sentiment Analysis (ABSA):** Uses two sequential `Sakonii/distilbert-base-nepali` encoders:
  1. **Aspect Span Extraction** (`O` / `B-ASP` / `I-ASP` sequence tagging) trained on hand-corrected customer-support sentences, paired with whole-word boundary enforcement and a greeting/filler denylist.
  2. **Aspect Polarity Classification** (`positive` / `negative` / `neutral`) trained with class-weighted loss; predictions with confidence below `0.55` default to `neutral` to avoid over-scoring factual service statements.
- **Transparent Risk Detection:** Instead of an opaque risk classifier without ground-truth risk labels, risk is computed by an inspectable rule over **customer-attributed negative aspects**: `≥ 5` is **High**, `3–4` is **Medium**, and `≤ 2` is **Low**. This acts as a triage prompt to listen rather than an automated judgement.
- **Nepali Summarization:** A fine-tuned `facebook/mbart-large-50` model (with decoder language forced to `ne_NP`) generates a single Nepali summary paragraph from the full transcript after speech models are released from memory.

---

## Evaluation & Findings

To avoid relying solely on synthetic or held-out development scores, the pipeline was evaluated on **15 real Nepali customer-service calls** manually annotated across all four layers (diarization RTTM, transcript, aspect spans/polarities, and reference summary):

| Stage | Metric | Mean Score (15 Real Calls) |
|---|---|---|
| **Diarization** | DER (strict, `0 s` collar) | `27%` |
| **Diarization** | DER (lenient, `0.25 s` collar) | `23%` |
| **Transcription** | Word Error Rate (WER) | `38%` |
| **Aspect Extraction** | Exact-Match Span F1 | `0.75` |
| **Aspect Polarity** | Macro-F1 (`positive` / `negative` / `neutral`) | `0.85` |
| **Summarization** | ROUGE-1 / ROUGE-2 / ROUGE-L | `77.22` / `65.91` / `73.24` |

- **Latency:** Average processing time was `26.9 s` per call on GPU versus `15.0 min` on an 8 GB CPU-only machine (where speech recognition dominates runtime).
- **User Acceptance Testing (`n = 8` independent testers):**
  - `8 / 8` understood the call from the generated summary without assistance.
  - Mean Likert ratings (1–5): **Usefulness `4.3`**, **Ease of following `4.1`**, **Transcript clarity `3.5`**, and **Reliance on transcript without audio `3.1`** — confirming that while the dashboard and summaries are effective for triage, the `38%` telephone WER makes audio playback essential for verification.

---

## Privacy, Scope & Limitations

- **Privacy & Datasets Omitted:** Real provider call recordings, customer phone numbers, agent identifiers, transcripts, and training/evaluation datasets are **excluded** from this repository for data protection and privacy reasons.
- **Known Limitations:** Telephone noise, overlapping speech, and Nepali–English code-switching contribute to a `38%` ASR WER, which caps downstream aspect and summary accuracy; the 15-call field test used a single annotator; and risk detection is a heuristic triage count without labelled risk ground truth.
