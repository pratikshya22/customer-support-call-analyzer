#!/usr/bin/env python3
"""CLI entry point for the call analysis pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from call_analyzer.config import PipelineConfig
from call_analyzer.orchestrator import CallAnalyzerPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AI-Based Call Conversation Analyzer — end-to-end pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Architecture (8 stages):
  1. Audio input          5. Sentiment analysis
  2. Pre-processing       6. Risk detection (hybrid)
  3. Speaker diarization  7. Summarization
  4. Transcription        8. Output generation

Examples:
  python run_pipeline.py path/to/call.wav
  python run_pipeline.py call.wav --output-dir ./results --whisper-model openai/whisper-base
  python run_pipeline.py call.wav --skip diarization transcription  # preprocessing only
        """,
    )
    parser.add_argument("audio", type=Path, help="Path to recorded call audio file")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"), help="Output directory")
    parser.add_argument("--call-id", type=str, default=None, help="Custom call identifier")
    parser.add_argument("--whisper-model", type=str, default="openai/whisper-small")
    parser.add_argument("--diarization-model", type=str, default="pyannote/speaker-diarization-community-1")
    parser.add_argument("--num-speakers", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--skip", nargs="*", default=[], help="Stages to skip (for testing)")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout")

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.audio.is_file():
        print(f"Error: audio file not found: {args.audio}", file=sys.stderr)
        return 1

    config = PipelineConfig(
        output_dir=args.output_dir,
        whisper_model=args.whisper_model,
        diarization_pipeline_id=args.diarization_model,
        num_speakers=args.num_speakers,
        device=args.device,
    )

    pipeline = CallAnalyzerPipeline(config)

    try:
        if args.skip:
            report = pipeline.analyze_staged(args.audio, call_id=args.call_id, skip=set(args.skip))
        else:
            report = pipeline.analyze(args.audio, call_id=args.call_id)
    except Exception as exc:
        logging.exception("Pipeline failed")
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print("\n" + "=" * 60)
        print(f"Call Analysis Complete: {report.call_id}")
        print("=" * 60)
        print(f"Duration:         {report.duration:.1f}s")
        print(f"Turns:            {len(report.turns)}")
        print(f"Overall Sentiment:{report.overall_sentiment.value}")
        print(f"Risk Level:       {report.overall_risk_level.value}")
        print(f"Call Outcome:     {report.call_outcome}")
        print(f"Risk Flags:       {len(report.risk_flags)}")
        if report.evaluation and report.evaluation.get("available"):
            ev = report.evaluation
            print(f"\nEvaluation (Obj 4):")
            print(f"  WER:          {_fmt(ev.get('wer'), pct=True)}")
            print(f"  DER (strict): {_fmt(ev.get('der_strict'), pct=True)}")
            print(f"  ROUGE-L:      {_fmt(ev.get('rougeL'))}")
            print(f"  Sentiment F1: {_fmt(ev.get('sentiment_macro_f1'))}")
            print(f"  Risk F1:      {_fmt(ev.get('risk_macro_f1'))}")
        print(f"\nSummary:\n{report.summary}")
        paths = report.metadata.get("output_paths", {})
        if paths:
            print(f"\nOutputs:")
            for kind, path in paths.items():
                print(f"  {kind}: {path}")

    return 0


def _fmt(val, pct=False):
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.2f}%" if pct else f"{float(val):.4f}"


if __name__ == "__main__":
    sys.exit(main())
