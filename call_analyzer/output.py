"""Stage 8: Output generation — JSON report, HTML dashboard, transcript export."""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from call_analyzer.models import (
    CallAnalysisReport,
    RiskLevel,
    SentimentLabel,
    SpeakerStats,
    SpeakerTurn,
)

logger = logging.getLogger(__name__)


def generate_outputs(report: CallAnalysisReport, output_dir: Path) -> dict[str, Path]:
    """Write all output artifacts and return paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / "analysis_report.json",
        "html": output_dir / "analysis_report.html",
        "transcript": output_dir / "transcript.txt",
    }

    paths["json"].write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    paths["transcript"].write_text(_format_transcript_text(report.turns), encoding="utf-8")
    paths["html"].write_text(_render_html(report), encoding="utf-8")

    logger.info("Reports written to %s", output_dir)
    return paths


def build_speaker_stats(turns: list[SpeakerTurn]) -> list[SpeakerStats]:
    by_speaker: dict[str, list[SpeakerTurn]] = {}
    for turn in turns:
        by_speaker.setdefault(turn.speaker_id, []).append(turn)

    stats: list[SpeakerStats] = []
    for speaker_id, speaker_turns in sorted(by_speaker.items()):
        sentiments = Counter(t.sentiment.value for t in speaker_turns if t.text.strip())
        dominant = sentiments.most_common(1)[0][0] if sentiments else "neutral"
        stats.append(
            SpeakerStats(
                speaker_id=speaker_id,
                total_duration=sum(t.duration for t in speaker_turns),
                turn_count=len(speaker_turns),
                dominant_sentiment=dominant,
                risk_count=sum(len(t.risks) for t in speaker_turns),
            )
        )
    return stats


def _format_transcript_text(turns: list[SpeakerTurn]) -> str:
    lines = ["=" * 60, "CALL TRANSCRIPT", "=" * 60, ""]
    for turn in turns:
        if not turn.text.strip():
            continue
        ts = f"[{turn.start:6.1f}s - {turn.end:6.1f}s]"
        risk_tag = f" ⚠ {len(turn.risks)} risk(s)" if turn.risks else ""
        lines.append(f"{ts} {turn.speaker_id} ({turn.sentiment.value}){risk_tag}")
        lines.append(f"  {turn.text.strip()}")
        lines.append("")
    return "\n".join(lines)


def _render_html(report: CallAnalysisReport) -> str:
    sentiment_color = {
        "positive": "#22c55e",
        "neutral": "#64748b",
        "negative": "#ef4444",
    }
    risk_color = {
        "low": "#22c55e",
        "medium": "#f59e0b",
        "high": "#f97316",
        "critical": "#ef4444",
    }

    turn_rows = []
    for turn in report.turns:
        if not turn.text.strip():
            continue
        risks_html = ""
        if turn.risks:
            badges = " ".join(
                f'<span class="badge risk">{r.category}</span>' for r in turn.risks
            )
            risks_html = f'<div class="risks">{badges}</div>'
        turn_rows.append(
            f"""
            <div class="turn">
              <div class="turn-header">
                <span class="speaker">{turn.speaker_id}</span>
                <span class="time">{turn.start:.1f}s – {turn.end:.1f}s</span>
                <span class="sentiment" style="color:{sentiment_color.get(turn.sentiment.value, '#64748b')}">
                  {turn.sentiment.value}
                </span>
              </div>
              <p class="text">{_escape(turn.text)}</p>
              {risks_html}
            </div>"""
        )

    risk_items = ""
    for flag in report.risk_flags:
        risk_items += f"""
        <li>
          <strong>{flag.category}</strong> ({flag.level.value})
          — {flag.description}
          <em>[{flag.source}: {_escape(flag.trigger)}]</em>
        </li>"""

    speaker_rows = ""
    for s in report.speaker_stats:
        speaker_rows += f"""
        <tr>
          <td>{s.speaker_id}</td>
          <td>{s.turn_count}</td>
          <td>{s.total_duration:.1f}s</td>
          <td>{s.dominant_sentiment}</td>
          <td>{s.risk_count}</td>
        </tr>"""

    coaching_items = ""
    for tip in report.coaching_recommendations:
        coaching_items += f"<li>{_escape(tip)}</li>"

    eval_html = ""
    if report.evaluation and report.evaluation.get("available"):
        ev = report.evaluation
        eval_html = f"""
  <h2>Evaluation Metrics (Objective 4)</h2>
  <table>
    <thead><tr><th>Metric</th><th>Value</th></tr></thead>
    <tbody>
      <tr><td>WER</td><td>{_fmt_pct(ev.get('wer'))}</td></tr>
      <tr><td>DER (strict)</td><td>{_fmt_pct(ev.get('der_strict'))}</td></tr>
      <tr><td>DER (lenient)</td><td>{_fmt_pct(ev.get('der_lenient'))}</td></tr>
      <tr><td>ROUGE-1</td><td>{_fmt_score(ev.get('rouge1'))}</td></tr>
      <tr><td>ROUGE-2</td><td>{_fmt_score(ev.get('rouge2'))}</td></tr>
      <tr><td>ROUGE-L</td><td>{_fmt_score(ev.get('rougeL'))}</td></tr>
      <tr><td>Sentiment macro-F1</td><td>{_fmt_score(ev.get('sentiment_macro_f1'))}</td></tr>
      <tr><td>Risk macro-F1</td><td>{_fmt_score(ev.get('risk_macro_f1'))}</td></tr>
    </tbody>
  </table>"""

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Call Analysis — {report.call_id}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #1e293b; }}
    h1 {{ font-size: 1.5rem; }}
    .summary-box {{ background: #f8fafc; border-left: 4px solid #3b82f6; padding: 1rem; margin: 1rem 0; }}
    .metrics {{ display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }}
    .metric {{ background: #f1f5f9; padding: 0.75rem 1rem; border-radius: 8px; }}
    .metric strong {{ display: block; font-size: 1.2rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 0.5rem 0.75rem; text-align: left; }}
    th {{ background: #f8fafc; }}
    .turn {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.75rem; margin: 0.5rem 0; }}
    .turn-header {{ display: flex; gap: 1rem; font-size: 0.85rem; color: #64748b; margin-bottom: 0.25rem; }}
    .speaker {{ font-weight: 600; color: #334155; }}
    .text {{ margin: 0.25rem 0; }}
    .badge {{ display: inline-block; background: #fef2f2; color: #b91c1c; padding: 0.15rem 0.5rem;
              border-radius: 4px; font-size: 0.75rem; margin-right: 0.25rem; }}
    .risks {{ margin-top: 0.25rem; }}
    footer {{ margin-top: 2rem; font-size: 0.8rem; color: #94a3b8; }}
  </style>
</head>
<body>
  <h1>Call Conversation Analysis Report</h1>
  <p>Call ID: <code>{report.call_id}</code> · Duration: {report.duration:.1f}s</p>

  <div class="metrics">
    <div class="metric">
      <strong style="color:{sentiment_color.get(report.overall_sentiment.value)}">{report.overall_sentiment.value.title()}</strong>
      Overall Sentiment
    </div>
    <div class="metric">
      <strong style="color:{risk_color.get(report.overall_risk_level.value)}">{report.overall_risk_level.value.title()}</strong>
      Risk Level
    </div>
    <div class="metric">
      <strong>{len(report.turns)}</strong>
      Speaker Turns
    </div>
    <div class="metric">
      <strong>{len(report.risk_flags)}</strong>
      Risk Flags
    </div>
    <div class="metric">
      <strong style="color:#3b82f6">{report.call_outcome.replace('_', ' ').title()}</strong>
      Call Outcome
    </div>
  </div>

  <h2>Summary</h2>
  <div class="summary-box">{_escape(report.summary).replace(chr(10), "<br>")}</div>

  <h2>Call Outcome</h2>
  <p><strong>{report.call_outcome.replace('_', ' ').title()}</strong>
     (confidence: {report.outcome_confidence:.0%})</p>
  <ul>{"".join(f"<li>{_escape(e)}</li>" for e in report.outcome_evidence) or "<li>No specific evidence</li>"}</ul>

  <h2>Coaching Recommendations</h2>
  <ul>{coaching_items or "<li>No coaching flags</li>"}</ul>

  <h2>Speaker Statistics</h2>
  <table>
    <thead><tr><th>Speaker</th><th>Turns</th><th>Duration</th><th>Sentiment</th><th>Risks</th></tr></thead>
    <tbody>{speaker_rows}</tbody>
  </table>

  <h2>Risk Flags</h2>
  <ul>{risk_items or "<li>No risks detected</li>"}</ul>

  <h2>Turn-by-Turn Transcript</h2>
  {"".join(turn_rows)}

  {eval_html}

  <footer>Generated {generated} · AI-Based Call Conversation Analyzer (FYP)</footer>
</body>
</html>"""


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _fmt_pct(val) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.2f}%"


def _fmt_score(val) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.4f}"
