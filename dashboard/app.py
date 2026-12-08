"""
Customer Support Call Analyzer — Minimalistic Dashboard
Run:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from call_analyzer.config import PipelineConfig
from call_analyzer.data_discovery import list_completed_reports

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Call Analyzer",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# CSS — hide Streamlit chrome, inject minimalistic design system
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
#MainMenu, header, footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
.stDeployButton,
[data-testid="collapsedControl"] {
    display: none !important;
}

html, body, [data-testid="stAppViewContainer"],
[data-testid="stMarkdown"], .stButton button, label, input, textarea {
    font-family: Georgia, "Times New Roman", Times, serif;
    color: #1c1c1c;
}
[data-testid="stAppViewContainer"] {
    background: #f4f2ec;
}
[data-testid="stMain"] > div,
[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1180px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-top: 1.4rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}
[class*="st-key-date_filter"] {
    background: #fff;
    border: 1px solid #c8c4bc;
    border-radius: 2px;
    padding: 0.85rem 0.9rem 0.7rem;
    position: sticky;
    top: 0.75rem;
}
.filter-title {
    font-size: 1.05rem;
    font-weight: 500;
    margin: 0 0 0.15rem;
    padding-bottom: 0.35rem;
    border-bottom: 1px solid #c8c4bc;
}
.filter-note {
    margin: 0.55rem 0 0.15rem;
    font-size: 0.86rem;
    color: #444;
    line-height: 1.4;
}

h1, h2, h3 { font-weight: 500; letter-spacing: 0; }

.app-header {
    border-bottom: 1px solid #1c1c1c;
    padding: 0 0 0.85rem;
    margin-bottom: 1.5rem;
}
.app-header h1 {
    font-size: 1.7rem;
    font-weight: 500;
    margin: 0 0 0.2rem;
    color: #1c1c1c !important;
}
.app-header p {
    margin: 0;
    font-size: 0.95rem;
    color: #444;
}

.section-title {
    font-size: 1.05rem;
    font-weight: 500;
    color: #1c1c1c;
    margin: 1.6rem 0 0.7rem;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid #c8c4bc;
}

[data-testid="stFileUploader"] section {
    background: #fff !important;
    border: 1px solid #b9b4aa !important;
    border-radius: 2px !important;
    padding: 0.75rem 1rem !important;
}
[data-testid="stFileUploader"] label {
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    color: #1c1c1c !important;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #444 !important;
}

.stButton > button {
    border-radius: 2px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: #1f3a5f !important;
    color: #fff !important;
    border: 1px solid #1f3a5f !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: #162a45 !important;
}
.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"] {
    background: #fff !important;
    color: #1c1c1c !important;
    border: 1px solid #8a847a !important;
}
.stButton > button[kind="secondary"]:hover,
.stButton > button[data-testid="stBaseButton-secondary"]:hover {
    background: #f7f5f0 !important;
    border-color: #1c1c1c !important;
}

/* Action row: icon and label stay on one line, same height.
   Streamlit wraps the icon and label in a block span inside a flex
   parent, which blockifies "display: inline" back into a column. */
[data-testid="stColumn"] .stButton > button,
[data-testid="stDownloadButton"] button,
[class*="st-key-del_"] button {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: center !important;
    height: 2.4rem !important;
    min-height: 2.4rem !important;
    max-height: 2.4rem !important;
    padding: 0 0.65rem !important;
    line-height: 1 !important;
    white-space: nowrap !important;
    width: 100% !important;
}
[data-testid="stDownloadButton"] button > div,
[class*="st-key-del_"] button > div,
[data-testid="stDownloadButton"] button span,
[class*="st-key-del_"] button span {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.35rem !important;
    width: auto !important;
    max-width: none !important;
    height: auto !important;
    white-space: nowrap !important;
}
[data-testid="stDownloadButton"] [data-testid="stMarkdownContainer"],
[class*="st-key-del_"] [data-testid="stMarkdownContainer"],
[data-testid="stDownloadButton"] button p,
[class*="st-key-del_"] button p,
[data-testid="stColumn"] .stButton button p {
    display: inline !important;
    width: auto !important;
    margin: 0 !important;
    white-space: nowrap !important;
}
[data-testid="stDownloadButton"] [data-testid="stIconMaterial"],
[data-testid="stDownloadButton"] svg,
[class*="st-key-del_"] [data-testid="stIconMaterial"],
[class*="st-key-del_"] svg {
    color: #111 !important;
    fill: #111 !important;
    font-size: 1.05rem !important;
    width: 1.05rem !important;
    height: 1.05rem !important;
    margin: 0 !important;
    flex: 0 0 auto !important;
}

.call-card {
    background: #fff;
    border: 1px solid #c8c4bc;
    border-radius: 2px;
    padding: 0.9rem 1rem 0.7rem;
    margin: 0 0 0.75rem;
}
.call-card.is-new {
    border-color: #1f3a5f;
}
.call-card-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 0.25rem;
}
.call-card-name {
    font-weight: 600;
    font-size: 1rem;
}
.call-card-id {
    font-size: 0.78rem;
    color: #666;
    margin-top: 0.1rem;
}
.call-card-date {
    font-size: 0.85rem;
    color: #444;
    white-space: nowrap;
}
.call-meta {
    font-size: 0.85rem;
    color: #333;
    margin: 0.35rem 0 0.5rem;
}
.call-new {
    font-style: italic;
    font-weight: 500;
    margin-left: 0.4rem;
    color: #1f3a5f;
}

.date-group-header {
    margin: 1.4rem 0 0.55rem;
    padding-bottom: 0.25rem;
    border-bottom: 1px solid #1c1c1c;
    font-size: 1.15rem;
    font-weight: 500;
    color: #1c1c1c;
}
.date-group-count {
    font-size: 0.85rem;
    font-weight: 400;
    color: #555;
    margin-left: 0.4rem;
}

.badge {
    display: inline;
    font-size: 0.85rem;
    font-weight: 500;
    text-transform: none;
    letter-spacing: 0;
    margin-right: 0.35rem;
}
.badge-positive { color: #1d4d2c; }
.badge-negative { color: #7a1f1f; }
.badge-disappointed { color: #7a4e1f; }
.badge-sad { color: #1f3d7a; }
.badge-neutral  { color: #333; }
.badge-low      { color: #1d4d2c; }
.badge-medium   { color: #6b4e16; }
.badge-high     { color: #7a1f1f; }
.badge-critical { color: #7a1f1f; }

.summary-block {
    border-top: 1px solid #e4e0d8;
    padding: 0.55rem 0 0.15rem;
    margin: 0.15rem 0 0;
    font-size: 0.95rem;
    line-height: 1.55;
    color: #222;
}
.summary-block p { margin: 0; }

.detail-section {
    background: #fff;
    border: 1px solid #c8c4bc;
    border-radius: 2px;
    padding: 0.9rem 1rem;
    margin-top: 0.5rem;
}
.timing-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.65rem 1.25rem;
    margin: 0.35rem 0 0.15rem;
}
.timing-item {
    border-bottom: 1px solid #e4e0d8;
    padding: 0.15rem 0 0.4rem;
    min-width: 0;
}
.timing-label {
    font-size: 0.78rem;
    color: #555;
    line-height: 1.3;
}
.timing-value {
    font-size: 1.05rem;
    font-weight: 600;
    color: #1c1c1c;
    line-height: 1.35;
    white-space: nowrap;
}
.timing-overall .timing-value { color: #1f3a5f; }
.turn-row {
    display: flex;
    gap: 0.85rem;
    padding: 0.55rem 0;
    border-bottom: 1px solid #ece8e0;
    font-size: 0.9rem;
}
.turn-row:last-child { border-bottom: none; }
.turn-meta { min-width: 130px; flex-shrink: 0; }
.turn-speaker { font-weight: 600; display: block; }
.turn-time { font-size: 0.78rem; color: #555; }
.turn-text { flex: 1; line-height: 1.45; }
.turn-badges { flex-shrink: 0; text-align: right; }
.absa-role h4 { margin: 0.9rem 0 0.2rem; font-size: 1rem; }
.absa-item { padding: 0.55rem 0; border-bottom: 1px solid #ece8e0; }
.absa-meta { font-size: 0.78rem; color: #555; font-weight: 600; }
.absa-text { line-height: 1.45; }
.absa-aspect { margin-top: 0.28rem; font-size: 0.85rem; }
.absa-empty { color: #666; font-size: 0.85rem; margin: 0.2rem 0 0.4rem; }

.risk-item {
    display: flex;
    gap: 0.45rem;
    padding: 0.4rem 0;
    font-size: 0.9rem;
    border-bottom: 1px solid #ece8e0;
}
.risk-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-top: 0.4rem;
    flex-shrink: 0;
}
.risk-dot-low { background: #2f6b3a; }
.risk-dot-medium { background: #8a6a20; }
.risk-dot-high, .risk-dot-critical { background: #8a2a2a; }

.empty-state {
    padding: 0.4rem 0 0.8rem;
    color: #444;
    font-size: 0.95rem;
}

[data-testid="stExpander"] {
    border: 1px solid #c8c4bc !important;
    border-radius: 2px !important;
    background: #fff !important;
}
.stProgress > div > div {
    background: #1f3a5f !important;
}
[data-testid="stTabs"] button {
    font-family: Georgia, "Times New Roman", Times, serif !important;
}
hr {
    border: none;
    border-top: 1px solid #c8c4bc;
    margin: 1.25rem 0;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def init_session():
    defaults = {
        "last_report": None,
        "pipeline_running": False,
        "output_dir": str(ROOT / "outputs"),
        "analyzed_file_id": None,
        "detail_view_id": None,
        "just_analyzed_id": None,
        "success_message": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def get_config() -> PipelineConfig:
    token = (st.session_state.get("hf_token_input") or "").strip() or None
    if token:
        os.environ["HF_TOKEN"] = token
    return PipelineConfig(
        output_dir=Path(st.session_state.output_dir),
        num_speakers=int(st.session_state.get("num_speakers", 2)),
        device=None,
        hf_token=token,
    )


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------
def _sentiment_badge(label: str) -> str:
    label = str(label).lower()
    cls = {
        "positive": "badge-positive",
        "happy": "badge-positive",
        "negative": "badge-negative",
        "angry": "badge-negative",
        "disappointed": "badge-disappointed",
        "sad": "badge-sad",
    }.get(label, "badge-neutral")
    return f'<span class="badge {cls}">{label}</span>'


def _risk_badge(level: str) -> str:
    level = str(level).lower()
    cls = {
        "low": "badge-low",
        "medium": "badge-medium",
        "high": "badge-high",
        "critical": "badge-critical",
    }.get(level, "badge-neutral")
    return f'<span class="badge {cls}">{level}</span>'


def _risk_dot(level: str) -> str:
    level = str(level).lower()
    return f'<span class="risk-dot risk-dot-{level}"></span>'


def _format_summary_html(summary: str) -> str:
    """Render call summary (free-form paragraph or legacy 3-field labels)."""
    if not summary:
        return "<em>No summary available.</em>"
    text = summary.strip()
    # Free-form mBART paragraph: keep as wrapped prose
    if "ग्राहकको समस्या" not in text and "एजेन्टको कार्य" not in text:
        return f"<p>{_escape(text)}</p>"
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            label, _, rest = line.partition(":")
            lines.append(f"<strong>{_escape(label.strip())}:</strong> {_escape(rest.strip())}")
        else:
            lines.append(_escape(line))
    return "<br>".join(lines)


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _format_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s" if m > 0 else f"{s}s"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
def render_header():
    st.markdown(
        """
        <div class="app-header">
            <h1>Call Analyzer</h1>
            <p>Reports of analyzed customer-support calls, listed by date.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Upload section
# ---------------------------------------------------------------------------
def render_upload_section():
    st.markdown('<div class="section-title">Analyze Call</div>', unsafe_allow_html=True)

    tab_upload, tab_dataset = st.tabs(["Upload audio", "Labeled dataset"])

    # Streamlit runs *both* tab bodies every rerun. Keep sources separate so the
    # dataset selectbox (always mounted) cannot overwrite an active upload.
    upload_path: Path | None = None
    upload_file_id: str | None = None
    upload_gt_stem: str | None = None
    dataset_path: Path | None = None
    dataset_file_id: str | None = None
    dataset_gt_stem: str | None = None

    with tab_upload:
        uploaded = st.file_uploader(
            "Audio file",
            type=["wav", "mp3", "flac", "m4a", "ogg"],
            help="WAV, MP3, FLAC, M4A, or OGG.",
            label_visibility="visible",
            key="dashboard_audio_uploader",
        )

        if uploaded is not None:
            data = uploaded.getvalue()
            tmp = Path(st.session_state.output_dir) / "uploads" / "dashboard"
            tmp.mkdir(parents=True, exist_ok=True)
            dest = tmp / uploaded.name
            dest.write_bytes(data)
            upload_path = dest
            upload_file_id = f"upload:{uploaded.name}:{len(data)}"
            upload_gt_stem = Path(uploaded.name).stem
            st.audio(data, format=f"audio/{Path(uploaded.name).suffix.lstrip('.')}")

    with tab_dataset:
        from call_analyzer.data_discovery import list_eval_ready_recordings

        bundles = list_eval_ready_recordings()
        options = []
        for b in bundles:
            tags = []
            if b.json_ref:
                tags.append("JSON")
            if b.rttm:
                tags.append("RTTM")
            if b.audio:
                tags.append("WAV")
            label = f"{b.stem}  [{'+'.join(tags) if tags else 'partial'}]"
            options.append((label, b))

        if not options:
            st.info("No labeled recordings found under dataset/ and json _gt/.")
        else:
            labels = [o[0] for o in options]
            choice = st.selectbox(
                "Select a ground-truth call",
                labels,
                index=0,
                key="dashboard_dataset_select",
            )
            selected = dict(options)[choice]
            dataset_gt_stem = selected.stem
            if selected.audio and selected.audio.is_file():
                dataset_path = selected.audio
                dataset_file_id = f"dataset:{selected.stem}"
                st.caption(f"Audio: `{selected.audio.name}`")
                st.audio(str(selected.audio))
            else:
                st.warning("Ground truth found but matching audio file is missing.")
            if dataset_path is not None and st.button(
                "Analyze selected call",
                key="analyze_dataset_call",
                type="primary",
            ):
                _run_pipeline(
                    dataset_path,
                    file_id=dataset_file_id,
                    gt_stem=dataset_gt_stem,
                    run_evaluation=bool(st.session_state.get("run_eval_gt", True)),
                )

    run_eval = st.checkbox(
        "Run WER / DER / ROUGE / F1 when ground truth exists",
        value=True,
        key="run_eval_gt",
    )

    if upload_path is not None:
        st.caption(f"Will analyze: **{upload_path.name}**")
        col1, col2, col3 = st.columns([2, 1, 2])
        with col2:
            analyze_clicked = st.button(
                "Analyze Call",
                type="primary",
                use_container_width=True,
            )
        if analyze_clicked:
            _run_pipeline(
                upload_path,
                file_id=upload_file_id,
                gt_stem=upload_gt_stem,
                run_evaluation=run_eval,
            )


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------
def _run_pipeline(
    audio_path: Path,
    file_id: str | None = None,
    gt_stem: str | None = None,
    run_evaluation: bool = True,
):
    try:
        from call_analyzer.data_discovery import find_ground_truth
        from call_analyzer.orchestrator import CallAnalyzerPipeline
    except ModuleNotFoundError as exc:
        st.error(
            f"Pipeline dependencies missing: `{exc.name}`. "
            "Install with `pip install -r requirements-pipeline.txt`."
        )
        return

    stem = gt_stem or audio_path.stem
    gt = find_ground_truth(stem)
    do_eval = bool(run_evaluation and (gt.json_ref or gt.rttm))

    config = get_config()
    pipeline = CallAnalyzerPipeline(config)
    progress = st.progress(0, text="Initializing pipeline…")
    st.session_state.pipeline_running = True
    st.session_state.last_report = None

    def on_progress(step: int, total: int, message: str) -> None:
        progress.progress(min(step / total, 1.0), text=f"{message}…")

    try:
        report = pipeline.analyze(
            audio_path,
            call_id=None,
            run_evaluation=do_eval,
            ground_truth_stem=stem,
            on_progress=on_progress,
        )
        progress.progress(1.0, text="Analysis complete")
        st.session_state.last_report = report.to_dict()
        st.session_state.analyzed_file_id = file_id
        st.session_state.pipeline_running = False
        st.session_state.detail_view_id = None  # keep list visible; user can expand
        st.session_state.just_analyzed_id = report.call_id
        st.session_state.success_message = f"Analysis complete: {report.call_id}"
        st.rerun()
    except Exception as exc:
        progress.empty()
        st.session_state.pipeline_running = False
        st.error(f"Pipeline failed: {exc}")
        with st.expander("Error details"):
            st.exception(exc)


# ---------------------------------------------------------------------------
# Analyzed calls list
# ---------------------------------------------------------------------------
def _load_reports() -> list[dict]:
    out_dir = Path(st.session_state.output_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    else:
        out_dir = out_dir.resolve()
    return list_completed_reports(out_dir)


def _report_day(item: dict) -> date | None:
    dt = _report_datetime(item.get("data") or {}, item.get("path"))
    if dt is None:
        return None
    return dt.astimezone().date()


def render_date_filter(report_days: list[date]) -> tuple[date | None, date | None]:
    """Inclusive date window. (None, None) means show every report."""
    with st.container(key="date_filter"):
        st.markdown('<div class="filter-title">Filter call reports</div>', unsafe_allow_html=True)
        st.caption("One day, or a from–to range.")
        mode = st.radio(
            "Show",
            ["All dates", "Single date", "Date range"],
            key="report_date_mode",
            label_visibility="collapsed",
        )
        if not report_days:
            st.markdown('<p class="filter-note">No dated reports yet.</p>', unsafe_allow_html=True)
            return None, None

        earliest, latest = min(report_days), max(report_days)
        if mode == "All dates":
            st.markdown(
                f'<p class="filter-note">Showing every analyzed call '
                f"({len(report_days)} date{'s' if len(report_days) != 1 else ''}).</p>",
                unsafe_allow_html=True,
            )
            return None, None

        if mode == "Single date":
            chosen = st.date_input(
                "Date",
                value=latest,
                min_value=earliest,
                max_value=latest,
                key="report_single_date",
            )
            if isinstance(chosen, tuple):
                chosen = chosen[0] if chosen else latest
            st.markdown(
                f'<p class="filter-note">Showing calls on {_escape(_format_ordinal_date(chosen))}.</p>',
                unsafe_allow_html=True,
            )
            st.button(
                "Clear filter",
                key="clear_single_date",
                use_container_width=True,
                on_click=_reset_date_filter,
            )
            return chosen, chosen

        start = st.date_input(
            "From",
            value=earliest,
            min_value=earliest,
            max_value=latest,
            key="report_date_from",
        )
        end = st.date_input(
            "To",
            value=latest,
            min_value=earliest,
            max_value=latest,
            key="report_date_to",
        )
        if isinstance(start, tuple):
            start = start[0] if start else earliest
        if isinstance(end, tuple):
            end = end[0] if end else latest
        if start > end:
            start, end = end, start
            st.caption("From was after To, so the dates were swapped.")
        st.markdown(
            f'<p class="filter-note">Showing calls from {_escape(_format_ordinal_date(start))} '
            f"to {_escape(_format_ordinal_date(end))}.</p>",
            unsafe_allow_html=True,
        )
        st.button(
            "Clear filter",
            key="clear_date_range",
            use_container_width=True,
            on_click=_reset_date_filter,
        )
        return start, end


def _reset_date_filter() -> None:
    st.session_state.report_date_mode = "All dates"


def render_analyzed_calls(reports: list[dict], start: date | None, end: date | None):
    st.markdown('<div class="section-title">Analyzed Calls</div>', unsafe_allow_html=True)

    if st.session_state.get("success_message"):
        st.success(st.session_state.success_message)
        st.session_state.success_message = None

    if not reports:
        st.markdown(
            """
            <div class="empty-state">
                <p>No analyzed calls yet.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Pin the just-analyzed call to the very top of the list
    just_id = st.session_state.get("just_analyzed_id")
    if just_id:
        reports.sort(
            key=lambda r: (
                0 if (r.get("call_id") == just_id or r["data"].get("call_id") == just_id) else 1,
                -_report_sort_ts(r),
            )
        )

    # Group by local calendar date (newest date first)
    groups: dict[object, list[dict]] = defaultdict(list)
    for item in reports:
        data = item["data"]
        dt = _report_datetime(data, item.get("path"))
        day = dt.astimezone().date() if dt else None
        groups[day].append({**item, "_dt": dt})

    dated_keys = sorted((d for d in groups if d is not None), reverse=True)
    undated_keys = [d for d in groups if d is None]
    if start is not None and end is not None:
        dated_keys = [d for d in dated_keys if start <= d <= end]
        undated_keys = []
    if not dated_keys and not undated_keys:
        if start == end:
            message = f"No calls on {_format_ordinal_date(start)}."
        else:
            message = (
                f"No calls from {_format_ordinal_date(start)} to {_format_ordinal_date(end)}."
            )
        st.markdown(
            f'<div class="empty-state"><p>{_escape(message)}</p></div>',
            unsafe_allow_html=True,
        )
        return
    for day in dated_keys + undated_keys:
        items = groups[day]
        # Keep just-analyzed first within its day, then newest
        items.sort(
            key=lambda x: (
                0
                if just_id
                and (x.get("call_id") == just_id or x["data"].get("call_id") == just_id)
                else 1,
                -(_aware_ts(x.get("_dt"))),
            )
        )
        label = _format_ordinal_date(day) if day else "Unknown date"
        st.markdown(
            f'<div class="date-group-header">{_escape(label)}'
            f'<span class="date-group-count">({len(items)} call{"s" if len(items) != 1 else ""})</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        for item in items:
            data = item["data"]
            call_id = data.get("call_id", item["call_id"])
            report_path = Path(item["path"])
            highlight = just_id is not None and call_id == just_id
            try:
                _render_call_card(call_id, data, report_path=report_path, highlight=highlight)
            except Exception as exc:
                st.error(f"Could not render call `{call_id}`: {exc}")


def _aware_ts(dt: datetime | None) -> float:
    if dt is None:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _report_sort_ts(item: dict) -> float:
    dt = _report_datetime(item.get("data") or {}, item.get("path"))
    return _aware_ts(dt)


def _report_datetime(data: dict, report_path: Path | None = None) -> datetime | None:
    meta = data.get("metadata") or {}
    raw = meta.get("generated_at")
    if raw:
        try:
            dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            pass
    if report_path:
        try:
            target = report_path.parent if Path(report_path).name == "analysis_report.json" else Path(report_path)
            return datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc)
        except Exception:
            return None
    return None


def _format_ordinal_date(day) -> str:
    """e.g. 29th Sept 2026"""
    day_n = day.day
    if 11 <= day_n % 100 <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(day_n % 10, "th")
    month = day.strftime("%b")
    month = {"Sep": "Sept"}.get(month, month)
    return f"{day_n}{suffix} {month} {day.year}"


def _safe_key(call_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in call_id)[:80]


def _delete_report(report_path: Path, call_id: str) -> None:
    """Remove analysis output folder (or single JSON if flat)."""
    report_path = Path(report_path)
    if report_path.name == "analysis_report.json" and report_path.parent.name != Path(st.session_state.output_dir).name:
        target = report_path.parent
    else:
        target = report_path
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        else:
            target.unlink(missing_ok=True)
    if st.session_state.get("detail_view_id") == call_id:
        st.session_state.detail_view_id = None
    if st.session_state.get("just_analyzed_id") == call_id:
        st.session_state.just_analyzed_id = None
    if st.session_state.get("last_report") and st.session_state["last_report"].get("call_id") == call_id:
        st.session_state.last_report = None


def _load_download_bytes(report_path: Path, data: dict) -> tuple[bytes, str, str]:
    """Prefer HTML report for download; fall back to JSON."""
    report_path = Path(report_path)
    html_path = report_path.parent / "analysis_report.html" if report_path.name.endswith(".json") else None
    if html_path and html_path.is_file():
        return html_path.read_bytes(), "text/html", f"{report_path.parent.name}_report.html"
    payload = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
    name = f"{report_path.parent.name if report_path.name.endswith('.json') else report_path.stem}_report.json"
    return payload, "application/json", name


def _render_call_card(
    call_id: str,
    data: dict,
    report_path: Path | None = None,
    highlight: bool = False,
):
    """Render a single analyzed call as a card with summary, download, and delete."""

    risk_level = str(data.get("overall_risk_level", "low")).lower()
    duration = data.get("duration", 0)
    turns_count = len(data.get("turns", []))
    summary = data.get("summary", "")

    audio_path_str = data.get("audio_path", "")
    filename = Path(audio_path_str).name if audio_path_str else call_id

    generated_at = ""
    dt = _report_datetime(data, report_path)
    if dt:
        try:
            generated_at = dt.astimezone().strftime("%H:%M")
        except Exception:
            generated_at = dt.strftime("%H:%M")

    key = _safe_key(call_id)
    card_cls = "call-card is-new" if highlight else "call-card"
    badge = '<span class="call-new">new</span>' if highlight else ""

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="call-card-header">
                <div>
                    <span class="call-card-name">{_escape(filename)}</span>{badge}
                    <div class="call-card-id">{_escape(call_id)}</div>
                </div>
                <span class="call-card-date">{generated_at}</span>
            </div>
            <div class="call-meta">
                {_format_duration(duration)} · {turns_count} turns · risk {_risk_badge(risk_level)}
            </div>
            <div class="summary-block">
                {_format_summary_html(summary)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    is_expanded = st.session_state.get("detail_view_id") == call_id
    col_detail, col_dl, col_del, col_spacer = st.columns([1.35, 1.35, 1.15, 3.5])

    with col_detail:
        if not is_expanded:
            if st.button("View Details", key=f"detail_{key}", type="secondary", use_container_width=True):
                st.session_state.detail_view_id = call_id
                st.rerun()
        else:
            if st.button("Hide Details", key=f"hide_{key}", type="secondary", use_container_width=True):
                st.session_state.detail_view_id = None
                st.rerun()

    with col_dl:
        if report_path is not None:
            try:
                payload, mime, fname = _load_download_bytes(report_path, data)
                st.download_button(
                    label="Download",
                    data=payload,
                    file_name=fname,
                    mime=mime,
                    key=f"dl_{key}",
                    icon=":material/download:",
                    icon_position="left",
                    use_container_width=True,
                    help="Download analysis report",
                )
            except Exception:
                st.caption("Download unavailable")

    with col_del:
        if st.button(
            "Delete",
            key=f"del_{key}",
            icon=":material/delete:",
            use_container_width=True,
            help="Delete this analysis",
        ):
            if report_path is not None:
                _delete_report(report_path, call_id)
                st.toast(f"Deleted report: {call_id}")
                st.rerun()

    if is_expanded:
        _render_detail_view(data)


# ---------------------------------------------------------------------------
# Detail view
# ---------------------------------------------------------------------------
def _render_detail_view(data: dict):
    """Render expanded detail: transcript, risk, aspects, evaluation."""

    tab_transcript, tab_risk, tab_aspects, tab_eval = st.tabs([
        "Diarization & Transcript",
        "Risk Detection",
        "Aspect Sentiment",
        "Evaluation",
    ])

    turns = data.get("turns", [])

    # ── Tab 1: Diarization & Transcript ──
    with tab_transcript:
        # Speaker stats
        speaker_stats = data.get("speaker_stats", [])
        if speaker_stats:
            st.markdown("**Speaker Statistics**")
            cols = st.columns(len(speaker_stats))
            for i, s in enumerate(speaker_stats):
                with cols[i]:
                    st.markdown(
                        f"""
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:0.75rem 1rem; text-align:center;">
                            <div style="font-weight:600; font-size:0.9rem; color:#1e293b;">{_escape(s.get('speaker_id',''))}</div>
                            <div style="font-size:0.78rem; color:#64748b; margin-top:0.25rem;">{s.get('turn_count',0)} turns · {s.get('total_duration',0):.1f}s</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.markdown("---")
        st.markdown("**Turn-by-Turn Transcript**")

        if not turns:
            st.info("No diarized speaker turns in this recording.")
        else:
            for turn in turns:
                text = str(turn.get("text", "")).strip()
                if not text:
                    continue

                risks = turn.get("risks", [])
                speaker = turn.get("speaker_id", "SPEAKER")
                start = turn.get("start", 0)
                end = turn.get("end", 0)

                risk_html = ""
                if risks:
                    risk_html = " ".join(
                        f'<span class="badge badge-{r.get("level","medium")}">{_escape(r.get("category",""))}</span>'
                        for r in risks
                    )

                badges = f'<div class="turn-badges">{risk_html}</div>' if risk_html else ""
                row_html = (
                    '<div class="turn-row">'
                    '<div class="turn-meta">'
                    f'<span class="turn-speaker">{_escape(speaker)}</span>'
                    f'<span class="turn-time">{start:.1f}s – {end:.1f}s</span>'
                    "</div>"
                    f'<div class="turn-text">{_escape(text)}</div>'
                    f"{badges}"
                    "</div>"
                )
                st.html(row_html)

    # ── Tab 2: Risk Detection ──
    with tab_risk:
        overall = str(data.get("overall_risk_level", "low")).lower()
        risk_flags = data.get("risk_flags", []) or []
        st.markdown(
            f"**Overall call risk:** {_risk_badge(overall)}",
            unsafe_allow_html=True,
        )
        if not risk_flags:
            st.markdown(
                """
                <div class="empty-state">
                    <p>No risk assessment details available.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for flag in risk_flags:
                level = str(flag.get("level", overall or "medium")).lower()
                description = flag.get("description", "")
                source = flag.get("source", "llm")
                confidence = flag.get("confidence", 0)
                try:
                    conf_pct = f"{float(confidence):.0%}"
                except (TypeError, ValueError):
                    conf_pct = "—"

                st.markdown(
                    f"""
                    <div class="risk-item">
                        {_risk_dot(level)}
                        <div style="flex:1;">
                            <strong>Customer aspect risk</strong>
                            <span style="color:#94a3b8; font-size:0.78rem;"> ({_escape(str(source))}, {conf_pct})</span>
                            <div style="font-size:0.82rem; color:#475569; margin-top:2px;">{_escape(description)}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ── Tab 3: Aspect Sentiment ──
    with tab_aspects:
        _render_aspects_tab(turns, data)

    # ── Tab 4: Evaluation ──
    with tab_eval:
        _render_processing_times(data)
        st.markdown("---")
        ev = data.get("evaluation") or {}
        if not ev or not ev.get("available"):
            st.info(
                "Evaluation was not run or no ground truth matched this recording. "
                "Use the Labeled dataset tab and keep evaluation enabled."
            )
            for note in (ev.get("notes") or []):
                st.caption(note)
        else:
            st.success(f"Ground truth stem: **{ev.get('stem', 'N/A')}**")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("WER ↓", _pct(ev.get("wer")))
            m2.metric("DER strict ↓", _pct(ev.get("der_strict")))
            m3.metric("ROUGE-L ↑", _score(ev.get("rougeL")))
            m4.metric("Sentiment F1 ↑", _score(ev.get("sentiment_macro_f1")))
            m5, m6, m7, m8 = st.columns(4)
            m5.metric("DER lenient ↓", _pct(ev.get("der_lenient")))
            m6.metric("ROUGE-1 ↑", _score(ev.get("rouge1")))
            m7.metric("ROUGE-2 ↑", _score(ev.get("rouge2")))
            m8.metric("Risk F1 ↑", _score(ev.get("risk_macro_f1")))
            for note in ev.get("notes") or []:
                st.caption(note)
            with st.expander("Full evaluation JSON"):
                st.json(ev)


def _format_duration(val) -> str:
    if val is None:
        return "N/A"
    try:
        seconds = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if seconds < 0:
        return "N/A"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)} min {rem:.0f} s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours} h {int(minutes)} min"


def _render_processing_times(data: dict) -> None:
    """Show per-stage latency and overall analyze time from the saved report."""
    meta = data.get("metadata") or {}
    times = meta.get("stage_times_seconds") or {}
    stages = [
        ("Diarization", times.get("diarization")),
        ("Transcription", times.get("transcription")),
        ("Sentiment analysis", times.get("sentiment")),
        ("Risk detection", times.get("risk")),
        ("Summarization", times.get("summarization")),
    ]
    total = meta.get("total_time_seconds")
    if total is None and any(value is not None for _, value in stages):
        total = sum(float(value) for _, value in stages if value is not None)

    st.markdown("**Processing time**")
    if total is None and all(value is None for _, value in stages):
        st.caption("Processing times were not recorded for this report.")
        return

    cells = []
    for label, value in stages + [("Overall", total)]:
        extra = " timing-overall" if label == "Overall" else ""
        cells.append(
            f'<div class="timing-item{extra}">'
            f'<div class="timing-label">{_escape(label)}</div>'
            f'<div class="timing-value">{_escape(_format_duration(value))}</div>'
            "</div>"
        )
    st.html('<div class="timing-grid">' + "".join(cells) + "</div>")


def _pct(val) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.1f}%"


def _score(val) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.3f}"


def _aspect_label(info) -> str:
    if isinstance(info, dict):
        return str(info.get("label") or info.get("polarity") or info.get("sentiment") or "neutral")
    return str(info)


def _render_aspects_tab(turns: list, data: dict | None = None) -> None:
    del data
    rows = []
    for turn in turns:
        text = str(turn.get("text") or "").strip()
        aspects = turn.get("aspects") or {}
        if not text or not aspects:
            continue
        speaker = str(turn.get("speaker_id") or "")
        start = float(turn.get("start") or 0)
        end = float(turn.get("end") or 0)
        aspect_html = "".join(
            f'<div class="absa-aspect">{_escape(str(name))} {_sentiment_badge(_aspect_label(info))}</div>'
            for name, info in aspects.items()
        )
        rows.append(
            '<div class="absa-item">'
            f'<div class="absa-meta">{_escape(speaker)} · {start:.1f}s–{end:.1f}s</div>'
            f'<div class="absa-text">{_escape(text)}</div>'
            f"{aspect_html}"
            "</div>"
        )
    if not rows:
        st.html('<div class="empty-state"><p>No aspect-level sentiment for this call.</p></div>')
        return
    st.html("".join(rows))


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def render_settings():
    with st.expander("Settings"):
        col1, col2 = st.columns(2)
        with col1:
            st.text_input(
                "Hugging Face token",
                value=st.session_state.get("hf_token_input", ""),
                type="password",
                help="Required for pyannote diarization. Also read from HF_TOKEN env var.",
                key="hf_token_input",
            )
        with col2:
            st.number_input(
                "Expected speakers",
                min_value=1,
                max_value=6,
                value=int(st.session_state.get("num_speakers", 2)),
                key="num_speakers",
            )

        token = (st.session_state.get("hf_token_input") or "").strip()
        if token:
            os.environ["HF_TOKEN"] = token

        cfg = PipelineConfig(output_dir=Path(st.session_state.output_dir))
        hf_ok = bool(token or cfg.hf_token)

        col_status, col_models = st.columns(2)
        with col_status:
            if hf_ok:
                st.success("HF token detected")
            else:
                st.warning("Set HF_TOKEN for diarization")

        with col_models:
            st.markdown("**Model Registry**")
            for slot, info in cfg.model_summary().items():
                icon = {"finetuned": "✅", "baseline": "🔵", "placeholder": "⏳"}.get(info["source"], "❓")
                st.caption(f"{icon} {slot}: {info['source']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO)
    init_session()
    reports = _load_reports()
    report_days = sorted({day for item in reports if (day := _report_day(item)) is not None})
    main_col, filter_col = st.columns([2.55, 1], gap="large")
    with filter_col:
        start, end = render_date_filter(report_days)
    with main_col:
        render_header()
        render_upload_section()
        render_analyzed_calls(reports, start, end)
        st.markdown("---")
        render_settings()


if __name__ == "__main__":
    main()
