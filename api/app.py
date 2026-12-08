"""FastAPI webhook server for call audio ingestion and analysis."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from call_analyzer.config import PipelineConfig
from call_analyzer.orchestrator import CallAnalyzerPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Call Conversation Analyzer API",
    description=(
        "Webhook-based API for analyzing recorded customer calls with "
        "speaker diarization, sentiment analysis, and risk detection."
    ),
    version="0.1.0",
)

config = PipelineConfig()
pipeline = CallAnalyzerPipeline(config)

# In-memory job status (use Redis/DB in production)
_jobs: dict[str, dict] = {}


class AnalysisRequest(BaseModel):
    call_id: str | None = None
    num_speakers: int = 2


class JobStatus(BaseModel):
    call_id: str
    status: str
    message: str | None = None


@app.get("/")
def root():
    return {
        "service": "Call Conversation Analyzer",
        "version": "0.1.0",
        "endpoints": {
            "POST /analyze": "Upload audio and run full pipeline (diarize → transcribe → sentiment → risk → summarize)",
            "POST /webhook/analyze": "Upload audio and queue async analysis",
            "GET /status/{call_id}": "Check async job status",
            "GET /report/{call_id}": "Download JSON report",
            "GET /report/{call_id}/html": "Download HTML dashboard",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "device": config.device}


@app.post("/analyze")
async def analyze_sync(
    file: UploadFile = File(...),
    call_id: str | None = None,
    num_speakers: int = 2,
):
    """Synchronously analyze an uploaded call recording."""
    staged = await _save_upload(file)
    config.num_speakers = num_speakers
    try:
        report = pipeline.analyze(staged, call_id=call_id, run_evaluation=True)
        return JSONResponse(report.to_dict())
    except Exception as exc:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        _cleanup_temp(staged)


@app.post("/webhook/analyze", response_model=JobStatus)
async def analyze_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    call_id: str | None = None,
    num_speakers: int = 2,
):
    """Webhook endpoint: accept audio and process in background."""
    staged = await _save_upload(file)
    cid = call_id or staged.parent.name
    _jobs[cid] = {"status": "processing", "message": "Pipeline running"}

    background_tasks.add_task(_run_async, staged, cid, num_speakers)
    return JobStatus(call_id=cid, status="processing", message="Analysis queued")


@app.get("/status/{call_id}", response_model=JobStatus)
def job_status(call_id: str):
    job = _jobs.get(call_id)
    if not job:
        report_path = config.report_dir(call_id) / "analysis_report.json"
        if report_path.is_file():
            return JobStatus(call_id=call_id, status="completed")
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(call_id=call_id, **job)


@app.get("/report/{call_id}")
def get_report(call_id: str):
    path = config.report_dir(call_id) / "analysis_report.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(path, media_type="application/json", filename=f"{call_id}_report.json")


@app.get("/report/{call_id}/html")
def get_report_html(call_id: str):
    path = config.report_dir(call_id) / "analysis_report.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="HTML report not found")
    return FileResponse(path, media_type="text/html", filename=f"{call_id}_report.html")


async def _save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "upload.wav").suffix.lower()
    if suffix not in {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".wma"}:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {suffix}")

    tmp = Path(tempfile.mkdtemp()) / (file.filename or "upload.wav")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    tmp.write_bytes(content)
    return tmp


def _run_async(staged: Path, call_id: str, num_speakers: int) -> None:
    try:
        config.num_speakers = num_speakers
        pipeline.analyze(staged, call_id=call_id)
        _jobs[call_id] = {"status": "completed", "message": "Analysis finished"}
    except Exception as exc:
        logger.exception("Async analysis failed for %s", call_id)
        _jobs[call_id] = {"status": "failed", "message": str(exc)}
    finally:
        _cleanup_temp(staged)


def _cleanup_temp(path: Path) -> None:
    parent = path.parent
    if parent.name.startswith("tmp") or "tmp" in str(parent):
        shutil.rmtree(parent, ignore_errors=True)
