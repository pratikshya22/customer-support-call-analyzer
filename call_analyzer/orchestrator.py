"""End-to-end pipeline orchestrator — covers all 5 FYP objectives."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from call_analyzer.audio_input import ingest_file_upload
from call_analyzer.config import PipelineConfig
from call_analyzer.data_discovery import find_ground_truth
from call_analyzer.diarization import diarize
from call_analyzer.evaluation import evaluate_report, save_evaluation
from call_analyzer.models import CallAnalysisReport
from call_analyzer.output import build_speaker_stats, generate_outputs
from call_analyzer.outcome import coaching_recommendations, detect_call_outcome
from call_analyzer.preprocessing import preprocess_audio
from call_analyzer.risk import aggregate_risk_level, detect_risks
from call_analyzer.sentiment import aggregate_sentiment, analyze_sentiment
from call_analyzer.summarization import summarize_conversation
from call_analyzer.transcription import transcribe_turns

logger = logging.getLogger(__name__)

OBJECTIVES = {
    1: "Automated call transcription and analysis (eliminates manual review limitation)",
    2: "Nepali-English code-switched transcription and summarisation pipeline",
    3: "Unified report integrating diarisation, sentiment, risk, and call outcome",
    4: "Accuracy evaluation: WER, DER, ROUGE, macro-F1",
    5: "User-friendly dashboard for managers and team leads",
}


class CallAnalyzerPipeline:
    """
    Modular end-to-end call analysis pipeline.

    Architecture (FYP interim report Section 4.1):
      1. Audio input
      2. Pre-processing (VAD, normalization)
      3. Speaker diarization (pyannote.audio)
      4. Speaker-attributed transcription (IndicConformer)
      5. Turn-level sentiment analysis (transformer)
      6. Hybrid risk detection (rules + zero-shot model)
      7. Conversation summarization
      8. Call outcome detection + output generation
      9. Evaluation metrics (when ground truth available)
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()

    def analyze(
        self,
        audio_path: str | Path,
        call_id: str | None = None,
        run_evaluation: bool = False,
        ground_truth_stem: str | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> CallAnalysisReport:
        """Run the full pipeline on a recorded call.

        `on_progress(step, total, message)` is optional UI feedback.
        Evaluation is off by default for uploaded calls that have no ground truth.
        """
        t0 = time.perf_counter()
        stage_times: dict[str, float] = {}
        total_steps = 9

        def progress(step: int, message: str) -> None:
            logger.info("[%d/%d] %s", step, total_steps, message)
            if on_progress is not None:
                on_progress(step, total_steps, message)

        # Log which models will be used (fine-tuned vs baseline placeholders)
        self.config.model_registry.log_status()
        model_manifest = self.config.model_summary()

        # Stage 1: Audio input
        progress(1, "Ingesting audio")
        call_id, staged_path = ingest_file_upload(Path(audio_path), self.config, call_id)

        # Stage 2: Pre-processing
        progress(2, "Pre-processing audio")
        t = time.perf_counter()
        preprocessed = preprocess_audio(staged_path, self.config, call_id)
        stage_times["preprocessing"] = time.perf_counter() - t

        # Stage 3: Diarization
        progress(3, "Diarizing speakers")
        t = time.perf_counter()
        segments = diarize(preprocessed, self.config, call_id)
        stage_times["diarization"] = time.perf_counter() - t

        # Stage 4: Transcription
        progress(4, "Transcribing speaker turns")
        t = time.perf_counter()
        turns = transcribe_turns(preprocessed, segments, self.config)
        stage_times["transcription"] = time.perf_counter() - t

        # Stage 5: Sentiment
        progress(5, "Analyzing sentiment")
        t = time.perf_counter()
        turns = analyze_sentiment(turns, self.config)
        overall_sentiment = aggregate_sentiment(turns)
        stage_times["sentiment"] = time.perf_counter() - t

        # Stage 6: Risk detection
        progress(6, "Detecting risk and priority")
        t = time.perf_counter()
        turns, risk_flags = detect_risks(turns, self.config)
        overall_risk = aggregate_risk_level(risk_flags)
        stage_times["risk"] = time.perf_counter() - t

        # Stage 7: Summarization
        progress(7, "Summarizing conversation")
        t = time.perf_counter()
        summary = summarize_conversation(
            turns, self.config, overall_sentiment=overall_sentiment, risk_flags=risk_flags
        )
        stage_times["summarization"] = time.perf_counter() - t

        # Stage 8: Call outcome
        progress(8, "Determining call outcome")
        t = time.perf_counter()
        outcome, outcome_conf, outcome_evidence = detect_call_outcome(
            turns, risk_flags, overall_sentiment
        )
        coaching = coaching_recommendations(turns, outcome, risk_flags)
        stage_times["outcome"] = time.perf_counter() - t

        # Build report
        speaker_stats = build_speaker_stats(turns)
        stem = ground_truth_stem or Path(staged_path).stem
        for suffix in (".mp3", ".wav", ".flac"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]

        hyp_rttm = self.config.intermediate_dir(call_id) / "diarization.rttm"

        report = CallAnalysisReport(
            call_id=call_id,
            audio_path=str(staged_path),
            duration=preprocessed.duration,
            turns=turns,
            summary=summary,
            overall_sentiment=overall_sentiment,
            overall_risk_level=overall_risk,
            risk_flags=risk_flags,
            speaker_stats=speaker_stats,
            call_outcome=outcome.value,
            outcome_confidence=outcome_conf,
            outcome_evidence=outcome_evidence,
            coaching_recommendations=coaching,
            metadata={
                "pipeline_version": "0.2.0",
                "objectives_covered": list(OBJECTIVES.keys()),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "stage_times_seconds": {k: round(v, 2) for k, v in stage_times.items()},
                "total_time_seconds": round(time.perf_counter() - t0, 2),
                "ground_truth_stem": stem,
                "hypothesis_rttm": str(hyp_rttm) if hyp_rttm.is_file() else None,
                "models": model_manifest,
                "models_config": str(self.config.models_config_path),
            },
        )

        # Stage 9: Evaluation (Objective 4) — only when ground truth exists
        eval_metrics = None
        progress(9, "Writing report")
        if run_evaluation:
            t = time.perf_counter()
            gt = find_ground_truth(stem)
            eval_metrics = evaluate_report(report, gt, self.config.risk_rules_path)
            report.evaluation = eval_metrics.to_dict()
            stage_times["evaluation"] = time.perf_counter() - t
            if eval_metrics.available:
                logger.info(
                    "[9/9] Evaluation: WER=%s DER=%s ROUGE-L=%s",
                    eval_metrics.wer,
                    eval_metrics.der_strict,
                    eval_metrics.rougeL,
                )
            else:
                logger.info("[9/9] Evaluation skipped — no ground truth for '%s'", stem)

        report.metadata["stage_times_seconds"] = {k: round(v, 2) for k, v in stage_times.items()}
        report.metadata["total_time_seconds"] = round(time.perf_counter() - t0, 2)

        # Output generation (Objective 3 + 5)
        t = time.perf_counter()
        out_dir = self.config.report_dir(call_id)
        paths = generate_outputs(report, out_dir)
        if eval_metrics is not None and eval_metrics.available:
            paths["evaluation"] = save_evaluation(eval_metrics, out_dir)

        stage_times["output"] = time.perf_counter() - t
        report.metadata["output_paths"] = {k: str(v) for k, v in paths.items()}
        report.metadata["stage_times_seconds"]["output"] = round(stage_times["output"], 2)

        logger.info("[done] Reports saved to %s (total %.1fs)", out_dir, time.perf_counter() - t0)
        return report

    def analyze_staged(
        self,
        audio_path: str | Path,
        call_id: str | None = None,
        skip: set[str] | None = None,
    ) -> CallAnalysisReport:
        """Run pipeline with optional stage skipping (for module-level testing)."""
        skip = skip or set()
        call_id, staged_path = ingest_file_upload(Path(audio_path), self.config, call_id)
        preprocessed = preprocess_audio(staged_path, self.config, call_id)

        segments = [] if "diarization" in skip else diarize(preprocessed, self.config, call_id)
        turns = [] if "transcription" in skip else transcribe_turns(preprocessed, segments, self.config)

        if "sentiment" not in skip and turns:
            turns = analyze_sentiment(turns, self.config)
        overall_sentiment = aggregate_sentiment(turns)

        if "risk" not in skip and turns:
            turns, risk_flags = detect_risks(turns, self.config)
        else:
            risk_flags = []
        overall_risk = aggregate_risk_level(risk_flags)

        summary = (
            ""
            if "summarization" in skip
            else summarize_conversation(
                turns, self.config, overall_sentiment=overall_sentiment, risk_flags=risk_flags
            )
        )

        from call_analyzer.outcome import CallOutcome

        outcome = CallOutcome.INFORMATION_ONLY
        outcome_conf, outcome_evidence = 0.0, []
        coaching: list[str] = []
        if "outcome" not in skip and turns:
            outcome, outcome_conf, outcome_evidence = detect_call_outcome(
                turns, risk_flags, overall_sentiment
            )
            coaching = coaching_recommendations(turns, outcome, risk_flags)

        report = CallAnalysisReport(
            call_id=call_id,
            audio_path=str(staged_path),
            duration=preprocessed.duration,
            turns=turns,
            summary=summary,
            overall_sentiment=overall_sentiment,
            overall_risk_level=overall_risk,
            risk_flags=risk_flags,
            speaker_stats=build_speaker_stats(turns),
            call_outcome=outcome.value if hasattr(outcome, "value") else str(outcome),
            outcome_confidence=outcome_conf,
            outcome_evidence=outcome_evidence,
            coaching_recommendations=coaching,
            metadata={"stages_skipped": sorted(skip)},
        )
        generate_outputs(report, self.config.report_dir(call_id))
        return report
