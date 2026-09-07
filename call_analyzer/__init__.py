"""AI-Based Call Conversation Analyzer pipeline."""

from call_analyzer.models import CallAnalysisReport, RiskFlag, SpeakerTurn

__all__ = [
    "CallAnalyzerPipeline",
    "CallAnalysisReport",
    "SpeakerTurn",
    "RiskFlag",
]

__version__ = "0.1.0"


def __getattr__(name: str):
    if name == "CallAnalyzerPipeline":
        from call_analyzer.orchestrator import CallAnalyzerPipeline

        return CallAnalyzerPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
