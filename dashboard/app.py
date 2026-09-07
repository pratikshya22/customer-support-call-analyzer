"""
Call Conversation Analyzer Dashboard — FYP Objective 5

Run:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from call_analyzer.config import PipelineConfig
from call_analyzer.data_discovery import (
    default_dataset_paths,
    find_ground_truth,
    list_available_recordings,
    list_completed_reports,
)

OBJECTIVES = {
    1: "Automated call transcription and analysis (eliminates manual review limitation)",
    2: "Nepali-English code-switched transcription and summarisation pipeline",
    3: "Unified report integrating diarisation, sentiment, risk, and call outcome",
    4: "Accuracy evaluation: WER, DER, ROUGE, macro-F1",
    5: "User-friendly dashboard for managers and team leads",
}

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Call Conversation Analyzer",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded",
)

OBJECTIVE_ICONS = {1: "🤖", 2: "🌐", 3: "📋", 4: "📊", 5: "📈"}


def init_session():
    defaults = {
        "last_report": None,
        "pipeline_running": False,
        "output_dir": str(ROOT / "outputs"),
        "show_detail": False,
        "analyzed_file_id": None,
        "device_choice": "auto",
        "num_speakers": 2,
        "override_baseline": False,
        "whisper_model": "ai4bharat/indic-conformer-600m-multilingual",
        "diarization_model": "pyannote/speaker-diarization-community-1",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_config() -> PipelineConfig:
    """Build config; fine-tuned paths come from config/models.yaml by default."""
    token = (st.session_state.get("hf_token_input") or "").strip() or None
    if token:
        os.environ["HF_TOKEN"] = token
    kwargs = {
        "output_dir": Path(st.session_state.output_dir),
        "num_speakers": int(st.session_state.get("num_speakers", 2)),
        "device": None if st.session_state.get("device_choice", "auto") == "auto" else st.session_state.device_choice,
        "hf_token": token,
    }
    # Optional CLI-style overrides (otherwise model registry resolves paths)
    if st.session_state.get("override_baseline"):
        kwargs["whisper_model"] = st.session_state.get("whisper_model")
        kwargs["diarization_pipeline_id"] = st.session_state.get("diarization_model")
    return PipelineConfig(**kwargs)


def render_sidebar():
    st.sidebar.title("📞 Call Analyzer")
    st.sidebar.caption("AI-Based Call Conversation Analyzer (FYP)")

    page = st.sidebar.radio(
        "Navigation",
        [
            "▶️ Analyze Call",
            "🏠 Overview",
            "📋 Unified Report",
            "📊 Evaluation",
            "👥 Agent Coaching",
            "📁 History",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Pipeline Settings")
    st.session_state.output_dir = st.sidebar.text_input("Output directory", st.session_state.output_dir)
    st.session_state.num_speakers = st.sidebar.number_input("Expected speakers", 1, 6, int(st.session_state.num_speakers))
    st.session_state.device_choice = st.sidebar.selectbox("Device", ["auto", "cpu", "cuda"], index=["auto", "cpu", "cuda"].index(st.session_state.device_choice) if st.session_state.device_choice in {"auto", "cpu", "cuda"} else 0)
    device = None if st.session_state.device_choice == "auto" else st.session_state.device_choice

    st.sidebar.divider()
    st.sidebar.subheader("Model Registry")
    st.sidebar.caption("Fine-tuned checkpoints: `config/models.yaml`")
    cfg = PipelineConfig(output_dir=Path(st.session_state.output_dir), device=device)
    for slot, info in cfg.model_summary().items():
        icon = {"finetuned": "✅", "baseline": "🔵", "placeholder": "⏳"}.get(info["source"], "❓")
        st.sidebar.markdown(f"{icon} **{slot}** — `{info['source']}`")
        if info["source"] == "placeholder":
            st.sidebar.caption(f"Awaiting: `{info['finetuned_path']}`")

    with st.sidebar.expander("Override with baseline models"):
        st.session_state.override_baseline = st.checkbox("Use baseline overrides", value=False)
        st.session_state.whisper_model = st.selectbox(
            "ASR model",
            [
                "ai4bharat/indic-conformer-600m-multilingual",
                "ai4bharat/indicconformer_stt_ne_hybrid_ctc_rnnt_large",
            ],
            index=0,
        )
        st.caption("Both options decode **Nepali only** (`ne`). Other Indic languages are not used.")
        st.session_state.diarization_model = st.text_input(
            "Diarization baseline",
            "pyannote/speaker-diarization-community-1",
        )

    token_input = st.sidebar.text_input(
        "Hugging Face token",
        value=st.session_state.get("hf_token_input", ""),
        type="password",
        help="Required for pyannote diarization. Also read from HF_TOKEN or ~/.cache/huggingface/token.",
    )
    st.session_state.hf_token_input = token_input
    if token_input.strip():
        os.environ["HF_TOKEN"] = token_input.strip()

    hf_ok = bool(token_input.strip() or cfg.hf_token)
    st.sidebar.divider()
    if hf_ok:
        st.sidebar.success("HF token detected")
    else:
        st.sidebar.warning("Set HF_TOKEN for diarization")

    return page


def page_overview():
    st.title("Call Conversation Analyzer")
    st.markdown(
        "End-to-end pipeline for **speaker diarization**, **sentiment analysis**, "
        "**risk detection**, and **call outcome** on recorded Nepali-English customer calls."
    )

    cols = st.columns(5)
    for i, (obj_id, desc) in enumerate(OBJECTIVES.items()):
        with cols[i]:
            st.metric(f"Obj {obj_id}", OBJECTIVE_ICONS[obj_id])
            st.caption(desc[:60] + "…" if len(desc) > 60 else desc)

    st.divider()
    st.subheader("Model Registry (fine-tuned placeholders)")
    cfg = PipelineConfig()
    rows = []
    for slot, info in cfg.model_summary().items():
        rows.append({
            "Stage": slot,
            "Source": info["source"],
            "Active checkpoint": info["path"],
            "Fine-tuned path": info.get("finetuned_path") or "—",
            "Baseline fallback": info["baseline"],
            "Ready": info["ready"],
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.caption(
        "Edit `config/models.yaml` to point each stage at your trained checkpoints. "
        "Example after diarization fine-tuning: `finetuned_path: ./diarization_finetune/artifacts`"
    )

    st.divider()
    st.subheader("Pipeline Architecture")
    st.code(
        """
Audio Input → Pre-processing → Diarization → Transcription → Sentiment
     → Risk Detection → Summarization → Call Outcome → Evaluation → Dashboard
        """.strip(),
        language=None,
    )

    paths = default_dataset_paths()
    recordings = list_available_recordings(paths)
    with_audio = sum(1 for r in recordings if r.audio)
    with_gt = sum(1 for r in recordings if r.json_ref or r.rttm)

    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset recordings", len(recordings))
    c2.metric("With audio", with_audio)
    c3.metric("With ground truth", with_gt)

    reports = list_completed_reports(Path(st.session_state.output_dir))
    st.metric("Completed analyses", len(reports))


def page_analyze():
    st.title("Analyze Call")
    st.markdown(
        "Upload a recorded call. The pipeline diarizes speakers, transcribes each turn in **Nepali** "
        "(IndicConformer decoder `ne` only), scores **sentiment**, flags **risk / priority**, "
        "then shows a **summary** first. Open **View in detail** for the segment-wise transcript."
    )

    tab_upload, tab_dataset = st.tabs(["Upload audio", "Project dataset"])
    audio_path: Path | None = None
    gt_stem: str | None = None
    file_id: str | None = None

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload call recording",
            type=["wav", "mp3", "flac", "m4a", "ogg"],
            help="Customer–agent conversation in Nepali. IndicConformer transcribes Nepali only.",
        )
        if uploaded is not None:
            data = uploaded.getvalue()
            tmp = Path(st.session_state.output_dir) / "uploads" / "dashboard"
            tmp.mkdir(parents=True, exist_ok=True)
            dest = tmp / uploaded.name
            dest.write_bytes(data)
            audio_path = dest
            file_id = f"upload:{uploaded.name}:{len(data)}"
            st.audio(data, format=f"audio/{Path(uploaded.name).suffix.lstrip('.')}")
            st.caption(f"Saved to `{dest}`")

    with tab_dataset:
        paths = default_dataset_paths()
        recordings = [r for r in list_available_recordings(paths) if r.audio]
        if recordings:
            labels = [
                f"{r.stem} {'✓ GT' if r.json_ref or r.rttm else ''}"
                for r in recordings
            ]
            idx = st.selectbox("Select recording", range(len(recordings)), format_func=lambda i: labels[i])
            selected = recordings[idx]
            st.info(f"Audio: `{selected.audio}`")
            if selected.audio and selected.audio.is_file():
                st.audio(str(selected.audio))
            use_dataset = st.checkbox("Analyze this dataset recording", value=False)
            if use_dataset:
                audio_path = selected.audio
                gt_stem = selected.stem
                file_id = f"dataset:{selected.stem}"
        else:
            st.warning("No audio files found in `dataset/`. Upload a file instead.")

    run_eval = st.checkbox(
        "Also score against ground truth (WER / DER) when labels exist",
        value=False,
    )
    call_id = st.text_input("Call ID (optional)", placeholder="auto-generated if empty")
    st.caption(
        "Upload starts the pipeline automatically. First run can take several minutes on CPU. "
        "Transcription uses IndicConformer with the Nepali decoder only (`ne`)."
    )

    run_clicked = st.button(
        "Analyze call",
        type="primary",
        disabled=audio_path is None,
        use_container_width=True,
    )

    is_new_upload = bool(
        audio_path is not None
        and file_id
        and str(file_id).startswith("upload:")
        and st.session_state.analyzed_file_id != file_id
    )
    should_run = audio_path is not None and (run_clicked or is_new_upload)

    if should_run:
        _run_pipeline(audio_path, call_id=call_id or None, run_eval=run_eval, gt_stem=gt_stem, file_id=file_id)

    report_matches_current = (
        st.session_state.last_report
        and (not file_id or st.session_state.analyzed_file_id == file_id)
    )
    if report_matches_current:
        _render_overview(st.session_state.last_report)
        if not st.session_state.show_detail:
            if st.button("View in detail", type="secondary", use_container_width=True):
                st.session_state.show_detail = True
                st.rerun()
        else:
            if st.button("Hide details", use_container_width=True):
                st.session_state.show_detail = False
                st.rerun()
            _render_detail(st.session_state.last_report)


def _run_pipeline(audio_path: Path, call_id: str | None, run_eval: bool, gt_stem: str | None, file_id: str | None):
    try:
        from call_analyzer.orchestrator import CallAnalyzerPipeline
    except ModuleNotFoundError as exc:
        st.error(
            "Pipeline libraries are not installed in this environment. "
            f"Missing: `{exc.name}`"
        )
        return

    config = get_config()
    pipeline = CallAnalyzerPipeline(config)
    progress = st.progress(0, text="Starting pipeline…")
    st.session_state.pipeline_running = True
    st.session_state.last_report = None
    st.session_state.show_detail = False

    def on_progress(step: int, total: int, message: str) -> None:
        progress.progress(min(step / total, 1.0), text=f"[{step}/{total}] {message}")

    try:
        report = pipeline.analyze(
            audio_path,
            call_id=call_id,
            run_evaluation=run_eval,
            ground_truth_stem=gt_stem,
            on_progress=on_progress,
        )
        progress.progress(1.0, text="Complete")
        st.session_state.last_report = report.to_dict()
        st.session_state.last_call_id = report.call_id
        st.session_state.analyzed_file_id = file_id
        st.session_state.show_detail = False
        st.session_state.pipeline_running = False
        st.success(f"Analysis complete — call ID **{report.call_id}**")
        st.rerun()
    except Exception as exc:
        progress.empty()
        st.session_state.pipeline_running = False
        st.session_state.analyzed_file_id = file_id
        st.error(f"Pipeline failed: {exc}")
        with st.expander("Error details"):
            st.exception(exc)


def _render_summary(text: str) -> None:
    """Show the 3-field Nepali summary with line breaks preserved."""
    st.markdown(
        "\n\n".join(f"**{line}**" if ":" in line else line for line in str(text).splitlines())
        or text
    )


def _priority_label(report: dict) -> str:
    if report.get("priority"):
        return report["priority"]
    level = str(report.get("overall_risk_level", "low")).lower()
    return {
        "critical": "P1 — Critical",
        "high": "P2 — High",
        "medium": "P3 — Medium",
        "low": "P4 — Low",
    }.get(level, level.title())


def _render_overview(r: dict) -> None:
    st.divider()
    st.subheader("Call overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Duration", f"{r.get('duration', 0):.1f}s")
    c2.metric("Sentiment", str(r.get("overall_sentiment", "neutral")).title())
    c3.metric("Risk / priority", _priority_label(r))
    c4.metric("Turns", len(r.get("turns", [])))

    st.subheader("Summary")
    _render_summary(r.get("summary") or "No summary available.")

    flags = r.get("risk_flags") or []
    if flags:
        st.subheader("Risk flags")
        for flag in flags:
            level = str(flag.get("level", "medium")).title()
            st.warning(f"**{flag.get('category', 'risk')}** ({level}): {flag.get('description', '')}")
    else:
        st.success("No risk flags detected — priority is low.")

    sentiment = str(r.get("overall_sentiment", "neutral")).lower()
    if sentiment == "negative":
        st.caption("Overall tone is negative — review the detailed transcript for escalation cues.")
    elif sentiment == "positive":
        st.caption("Overall tone is positive.")
    else:
        st.caption("Overall tone is mixed / neutral.")


def _render_detail(r: dict) -> None:
    st.divider()
    st.subheader("Detailed diarization and transcription")
    st.caption("Each row is one speaker turn: who spoke, when, the transcript, sentiment, and any turn-level risks.")

    if r.get("speaker_stats"):
        st.dataframe(r["speaker_stats"], use_container_width=True, hide_index=True)

    turns = r.get("turns") or []
    if not turns:
        st.warning("No diarized speaker turns in this recording.")
        return

    for turn in turns:
        sentiment = turn.get("sentiment", "neutral")
        color = {"positive": "green", "negative": "red", "neutral": "gray"}.get(sentiment, "gray")
        risks = turn.get("risks") or []
        risk_badge = f"  ·  {len(risks)} risk(s)" if risks else ""
        st.markdown(
            f"**{turn.get('speaker_id', 'SPEAKER')}** "
            f"`{turn.get('start', 0):.1f}s – {turn.get('end', 0):.1f}s` "
            f":{color}[{sentiment}]{risk_badge}"
        )
        text = str(turn.get("text", "")).strip()
        st.write(text or "_No speech transcribed in this segment._")
        if risks:
            st.caption("Risks: " + ", ".join(str(x.get("category", "")) for x in risks))
        st.divider()


def page_report():
    st.title("📋 Unified Report")
    st.markdown("**Objective 3** — Consolidated view: diarisation, sentiment, risk, and call outcome.")

    report_data = _load_report_data()
    if not report_data:
        st.info("No report loaded. Run an analysis first or select from History.")
        return

    r = report_data
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Call ID", r["call_id"])
    c2.metric("Duration", f"{r['duration']:.1f}s")
    c3.metric("Sentiment", r["overall_sentiment"].title())
    c4.metric("Risk Level", r["overall_risk_level"].title())
    c5.metric("Outcome", r.get("call_outcome", "N/A").replace("_", " ").title())

    st.subheader("Summary")
    _render_summary(r.get("summary", "No summary available."))

    col_l, col_r = st.columns([2, 1])

    with col_l:
        st.subheader("Speaker-Attributed Transcript")
        for turn in r.get("turns", []):
            if not turn.get("text", "").strip():
                continue
            sentiment = turn.get("sentiment", "neutral")
            color = {"positive": "green", "negative": "red", "neutral": "gray"}.get(sentiment, "gray")
            risks = turn.get("risks", [])
            risk_badge = f" ⚠️ {len(risks)} risk(s)" if risks else ""
            st.markdown(
                f"**{turn['speaker_id']}** `{turn['start']:.1f}s–{turn['end']:.1f}s` "
                f":{color}[{sentiment}]{risk_badge}"
            )
            st.write(turn["text"])
            if risks:
                st.caption("Risks: " + ", ".join(x["category"] for x in risks))
            st.divider()

    with col_r:
        st.subheader("Speaker Statistics")
        if r.get("speaker_stats"):
            st.dataframe(r["speaker_stats"], use_container_width=True, hide_index=True)

        st.subheader("Risk Flags")
        flags = r.get("risk_flags", [])
        if flags:
            for f in flags:
                st.warning(f"**{f['category']}** ({f['level']}): {f['description']}")
        else:
            st.success("No risk flags detected")

        st.subheader("Outcome Evidence")
        for ev in r.get("outcome_evidence", []):
            st.caption(f"• {ev}")


def page_evaluation():
    st.title("📊 Evaluation Metrics")
    st.markdown("**Objective 4** — WER, DER, ROUGE, and macro-F1 against ground truth.")

    report_data = _load_report_data()
    if not report_data:
        st.info("No report loaded. Run an analysis with evaluation enabled.")
        return

    ev = report_data.get("evaluation")
    if not ev:
        st.warning("Evaluation was not run. Re-analyze with 'Run evaluation' checked.")
        return

    if not ev.get("available"):
        st.warning("No ground truth found for this recording.")
        for note in ev.get("notes", []):
            st.caption(note)
        return

    st.success(f"Ground truth stem: **{ev.get('stem', 'N/A')}**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("WER ↓", _pct(ev.get("wer")))
    c2.metric("DER strict ↓", _pct(ev.get("der_strict")))
    c3.metric("ROUGE-L ↑", _score(ev.get("rougeL")))
    c4.metric("Sentiment F1 ↑", _score(ev.get("sentiment_macro_f1")))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("DER lenient ↓", _pct(ev.get("der_lenient")))
    c6.metric("ROUGE-1 ↑", _score(ev.get("rouge1")))
    c7.metric("ROUGE-2 ↑", _score(ev.get("rouge2")))
    c8.metric("Risk F1 ↑", _score(ev.get("risk_macro_f1")))

    st.subheader("DER Components")
    components = ev.get("details", {}).get("der_components", {})
    if components:
        st.bar_chart(
            {
                "Miss": components.get("miss", 0) * 100,
                "False Alarm": components.get("false_alarm", 0) * 100,
                "Confusion": components.get("confusion", 0) * 100,
            }
        )

    with st.expander("Full evaluation JSON"):
        st.json(ev)


def page_coaching():
    st.title("👥 Agent Coaching")
    st.markdown("**Objective 5** — Actionable insights for managers and team leads.")

    report_data = _load_report_data()
    if not report_data:
        st.info("No report loaded. Run an analysis first.")
        return

    tips = report_data.get("coaching_recommendations", [])
    outcome = report_data.get("call_outcome", "unknown").replace("_", " ").title()
    st.metric("Call Outcome", outcome)

    st.subheader("Coaching Recommendations")
    for tip in tips:
        st.markdown(f"- {tip}")

    st.subheader("Per-Speaker Breakdown")
    for s in report_data.get("speaker_stats", []):
        with st.expander(f"{s['speaker_id']} — {s['turn_count']} turns, {s['total_duration']:.1f}s"):
            st.write(f"Dominant sentiment: **{s['dominant_sentiment']}**")
            st.write(f"Risk flags: **{s['risk_count']}**")
            speaker_turns = [
                t for t in report_data.get("turns", []) if t["speaker_id"] == s["speaker_id"]
            ]
            neg = sum(1 for t in speaker_turns if t.get("sentiment") == "negative")
            if neg:
                st.warning(f"{neg} negative-sentiment turn(s) — review de-escalation approach.")
            if s["risk_count"]:
                st.error("Policy/risk flags detected — schedule compliance review.")

    st.subheader("Decision Support Notice")
    st.caption(
        "This tool provides decision-making **support**, not automated judgement. "
        "Outputs may reflect biases in training data vs. actual Nepali-English speech patterns."
    )


def page_history():
    st.title("📁 Analysis History")

    reports = list_completed_reports(Path(st.session_state.output_dir))
    if not reports:
        st.info("No completed analyses yet. Run a call from the Analyze tab.")
        return

    for item in reversed(reports):
        data = item["data"]
        with st.expander(
            f"{data.get('call_id', item['call_id'])} — "
            f"{data.get('overall_sentiment', '?')} / {data.get('call_outcome', '?')}"
        ):
            c1, c2, c3 = st.columns(3)
            c1.write(f"Duration: {data.get('duration', 0):.1f}s")
            c2.write(f"Risk: {data.get('overall_risk_level', '?')}")
            c3.write(f"Turns: {len(data.get('turns', []))}")
            if st.button("Load report", key=f"load_{item['call_id']}"):
                st.session_state.last_report = data
                st.session_state.last_call_id = item["call_id"]
                st.rerun()


def _load_report_data() -> dict | None:
    if st.session_state.last_report:
        return st.session_state.last_report
    call_id = st.session_state.get("last_call_id")
    output_dir = Path(st.session_state.output_dir)
    candidates = []
    if call_id:
        candidates.append(output_dir / call_id / "analysis_report.json")
    candidates.append(output_dir / "analysis_report.json")
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def _pct(val) -> str:
    return f"{float(val) * 100:.2f}%" if val is not None else "N/A"


def _score(val) -> str:
    return f"{float(val):.4f}" if val is not None else "N/A"


def main():
    logging.basicConfig(level=logging.INFO)
    init_session()
    page = render_sidebar()

    pages = {
        "▶️ Analyze Call": page_analyze,
        "🏠 Overview": page_overview,
        "📋 Unified Report": page_report,
        "📊 Evaluation": page_evaluation,
        "👥 Agent Coaching": page_coaching,
        "📁 History": page_history,
    }
    pages[page]()


if __name__ == "__main__":
    main()
