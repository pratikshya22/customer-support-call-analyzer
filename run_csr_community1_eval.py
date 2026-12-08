"""Score pretrained community-1 on CSR_Call_Records files that have RTTM labels."""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from pyannote.audio import Pipeline
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

warnings.filterwarnings("ignore")
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ROOT = Path(__file__).resolve().parent
CSR = ROOT / "dataset" / "CSR_Call_Records"
OUT = ROOT / "csr_community1_eval"
OUT.mkdir(exist_ok=True)
PIPELINE_ID = "pyannote/speaker-diarization-community-1"
TARGET_SR = 16000


def get_token() -> str:
    for name in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(name):
            return os.environ[name].strip()
    cached = Path.home() / ".cache" / "huggingface" / "token"
    if cached.is_file() and cached.read_text(encoding="utf-8").strip():
        return cached.read_text(encoding="utf-8").strip()
    raise SystemExit("No Hugging Face token found (env or ~/.cache/huggingface/token).")


def read_rttm(path: Path) -> Annotation:
    ann = Annotation(uri=path.stem)
    track = 0
    with open(path, encoding="utf-8", errors="replace") as fp:
        for line in fp:
            fields = line.split()
            if len(fields) < 8 or fields[0].upper() != "SPEAKER":
                continue
            start, dur = float(fields[3]), float(fields[4])
            if dur <= 0:
                continue
            label = str(fields[7]).replace(" ", "_")
            ann[Segment(start, start + dur), track] = label
            track += 1
    return ann


def find_audio(stem: str) -> Path | None:
    exact = CSR / f"{stem}.wav"
    if exact.is_file():
        return exact
    # e.g. *.mp3.wav whose stem is stem + ".mp3"
    candidates = sorted(CSR.glob(f"{stem}*.wav"))
    for path in candidates:
        if path.stem == stem or path.stem.startswith(stem + "."):
            return path
    return None


def load_waveform(path: Path):
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    waveform = torch.from_numpy(data.T)  # (channel, time)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != TARGET_SR:
        waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)
        sr = TARGET_SR
    return {"waveform": waveform, "sample_rate": sr}


def main():
    token = get_token()
    print(f"token ok ({len(token)} chars), device=cpu")

    pairs = []
    for rttm in sorted(CSR.glob("*.rttm")):
        audio = find_audio(rttm.stem)
        if audio is None:
            print(f"SKIP (no audio): {rttm.name}")
            continue
        pairs.append((rttm, audio))
    print(f"labelled files: {len(pairs)}")
    if not pairs:
        raise SystemExit("No RTTM/audio pairs found.")

    print(f"loading {PIPELINE_ID} ...")
    pipeline = Pipeline.from_pretrained(PIPELINE_ID, token=token)
    pipeline.legacy = True
    pipeline.segmentation_batch_size = 8
    pipeline.embedding_batch_size = 4
    # CPU: keep batches small

    der_strict = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    der_lenient = DiarizationErrorRate(collar=0.25, skip_overlap=True)
    jer = JaccardErrorRate(collar=0.0, skip_overlap=False)

    rows = []
    for rttm, audio in pairs:
        uri = rttm.stem
        print(f"\n== {uri}")
        print(f"   audio: {audio.name}")
        reference = read_rttm(rttm)
        reference.uri = uri
        file_in = load_waveform(audio)
        duration = file_in["waveform"].shape[1] / file_in["sample_rate"]
        uem = Timeline([Segment(0.0, duration)])

        hypothesis = pipeline(file_in)
        if hasattr(hypothesis, "speaker_diarization"):
            hypothesis = hypothesis.speaker_diarization
        hypothesis.uri = uri

        detail = der_strict(reference, hypothesis, uem=uem, detailed=True)
        total = detail["total"] or 1.0
        d_len = der_lenient(reference, hypothesis, uem=uem)
        j = jer(reference, hypothesis, uem=uem)
        row = {
            "uri": uri,
            "duration_s": round(duration, 1),
            "ref_speakers": len(reference.labels()),
            "hyp_speakers": len(hypothesis.labels()),
            "DER_%": round(100 * detail["diarization error rate"], 2),
            "miss_%": round(100 * detail["missed detection"] / total, 2),
            "false_alarm_%": round(100 * detail["false alarm"] / total, 2),
            "confusion_%": round(100 * detail["confusion"] / total, 2),
            "DER_lenient_%": round(100 * d_len, 2),
            "JER_%": round(100 * j, 2),
        }
        rows.append(row)
        print(
            f"   DER {row['DER_%']:6.2f}%  (miss {row['miss_%']:.1f} / fa {row['false_alarm_%']:.1f} / "
            f"conf {row['confusion_%']:.1f})  lenient {row['DER_lenient_%']:.2f}%  JER {row['JER_%']:.2f}%"
        )
        with open(OUT / f"{uri}.rttm", "w", encoding="utf-8") as fp:
            hypothesis.write_rttm(fp)

    components = der_strict[:]
    total = components["total"] or 1.0
    summary = {
        "pipeline": PIPELINE_ID,
        "n_files": len(rows),
        "corpus_DER_%": round(100 * abs(der_strict), 2),
        "corpus_DER_lenient_%": round(100 * abs(der_lenient), 2),
        "corpus_JER_%": round(100 * abs(jer), 2),
        "miss_%": round(100 * components["missed detection"] / total, 2),
        "false_alarm_%": round(100 * components["false alarm"] / total, 2),
        "confusion_%": round(100 * components["confusion"] / total, 2),
        "per_file": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"Corpus DER (strict 0.0s collar):  {summary['corpus_DER_%']:.2f}%")
    print(f"Corpus DER (lenient 0.25s):       {summary['corpus_DER_lenient_%']:.2f}%")
    print(f"Corpus JER:                       {summary['corpus_JER_%']:.2f}%")
    print(f"  miss {summary['miss_%']:.2f}%  false_alarm {summary['false_alarm_%']:.2f}%  confusion {summary['confusion_%']:.2f}%")
    print(f"Wrote {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
