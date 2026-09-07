# High-score fine-tuning notebooks

These five notebooks train each pipeline stage on **open-source + in-domain CSR data**, with
regularisation so the model does not simply memorise a tiny labelled set.

| Notebook | Model | Primary metric (higher is better) | Target |
| --- | --- | --- | --- |
| `ft_01_diarization.ipynb` | pyannote community-1 segmentation | accuracy = 1 − DER | ≥ 80% (DER ≤ 20%) |
| `ft_02_indicconformer_asr.ipynb` | Nepali IndicConformer (NeMo) or Whisper-small LoRA | character accuracy = 1 − CER | ≥ 80% |
| `ft_03_absa_sentiment.ipynb` | XLM-R / DistilBERT aspect polarity | macro-F1, accuracy | ≥ 80% |
| `ft_04_risk_detection.ipynb` | multi-label DistilBERT/XLM-R | macro-F1 (val-tuned thresholds) | ≥ 80% |
| `ft_05_summarization.ipynb` | mT5 / Flan-T5 3-field summaries | ROUGE-L on field-format test | ≥ 80% |

SMOTE is used **only** for text classifiers (ABSA, risk) on **training embeddings/TF-IDF**.
It is not applied to raw audio (diarisation/ASR); those use noise, gain, and speed perturbation.

## How to run

Use the **parent** venv (torch + pyannote), not `FYP_implementation/.venv`.

```powershell
cd C:\Users\prati\Downloads\Sunway\fyp_report\FYP_implementation
..\.venv\Scripts\python.exe -m pip install imbalanced-learn nbformat rouge-score peft datasets evaluate jiwer
```

**GPU (Kaggle/Colab) recommended** for diarisation and IndicConformer. Text models (03–05) will
run on CPU.

```powershell
..\.venv\Scripts\python.exe -m jupyter notebook notebooks\ft_03_absa_sentiment.ipynb
```

Or train ABSA + risk from the command line:

```powershell
..\.venv\Scripts\python.exe notebooks\run_absa_and_risk.py
```

Checkpoints land in:

- `models/diarization/`
- `models/transcription/indicconformer/` or `models/transcription/whisper-finetuned-ne/`
- `models/sentiment/absa/`
- `models/risk/`
- `models/summarization/`

Metrics JSON: `finetune_runs/<task>/metrics.json`.

## Honest note on 80%

- **Diarisation / ASR:** the 80% bar is *accuracy* (1 − error). Live WifiNepal DER can still be
  worse than the labelled test split; report both.
- **ABSA / risk / field-summaries:** 80% is realistic on the held-out **synthetic+template** test
  set that matches training. Real unlabelled CSR text is scored separately and may be lower until
  you add manual labels.
- The notebooks **never train on the test split**. Early stopping watches **validation** only.
