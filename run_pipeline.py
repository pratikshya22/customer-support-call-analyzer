#!/usr/bin/env python3
"""CLI entry point for the call analysis pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from call_analyzer.config import PipelineConfig
from call_analyzer.data_discovery import find_ground_truth
from call_analyzer.orchestrator import CallAnalyzerPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AI-Based Call Conversation Analyzer — end-to-end pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py path/to/call.wav
  python run_pipeline.py dataset/infobay1.wav --evaluate
  python run_pipeline.py call.wav --evaluate --gt-stem infobay1 --json
        """,
    )
    parser.add_argument("audio", type=Path, help="Path to recorded call audio file")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"), help="Output directory")
    parser.add_argument("--call-id", type=str, default=None, help="Custom call identifier")
    parser.add_argument("--gt-stem", type=str, default=None, help="Ground-truth stem override for evaluation")
    parser.add_argument("--evaluate", action="store_true", help="Compute WER/DER/ROUGE/F1 when GT exists")
    parser.add_argument("--whisper-model", type=str, default=None, help="Deprecated; ASR comes from models.yaml")
    parser.add_argument("--diarization-model", type=str, default=None)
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

    gt_stem = args.gt_stem or args.audio.stem
    gt = find_ground_truth(gt_stem)
    run_eval = args.evaluate or bool(gt.json_ref or gt.rttm)
    if args.evaluate and not (gt.json_ref or gt.rttm):
        logging.warning("Evaluation requested but no GT found for stem=%s", gt_stem)

    cfg_kwargs: dict = {
        "output_dir": args.output_dir,
        "num_speakers": args.num_speakers,
        "device": args.device,
    }
    if args.whisper_model:
        cfg_kwargs["whisper_model"] = args.whisper_model
    if args.diarization_model:
        cfg_kwargs["diarization_pipeline_id"] = args.diarization_model

    config = PipelineConfig(**cfg_kwargs)
    pipeline = CallAnalyzerPipeline(config)

    try:
        if args.skip:
            report = pipeline.analyze_staged(args.audio, call_id=args.call_id, skip=set(args.skip))
        else:
            report = pipeline.analyze(
                args.audio,
                call_id=args.call_id,
                run_evaluation=run_eval,
                ground_truth_stem=gt_stem,
            )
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
        print(f"Aspect turns:     {sum(1 for t in report.turns if t.aspects)}")
        print(f"Risk Level:       {report.overall_risk_level.value}")
        print(f"Risk Flags:       {len(report.risk_flags)}")
        if report.evaluation and report.evaluation.get("available"):
            ev = report.evaluation
            print(f"\nEvaluation (Obj 4):")
            print(f"  WER:          {_fmt(ev.get('wer'), pct=True)}")
            print(f"  DER (strict): {_fmt(ev.get('der_strict'), pct=True)}")
            print(f"  DER (lenient):{_fmt(ev.get('der_lenient'), pct=True)}")
            print(f"  ROUGE-L:      {_fmt(ev.get('rougeL'))}")
            print(f"  Sentiment F1: {_fmt(ev.get('sentiment_macro_f1'))}")
            print(f"  Risk F1:      {_fmt(ev.get('risk_macro_f1'))}")
            for note in ev.get("notes") or []:
                print(f"  note: {note}")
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
