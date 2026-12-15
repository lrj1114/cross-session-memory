from daaam.config import PipelineConfig

__all__ = ["PipelineOrchestrator", "PipelineConfig"]


def __getattr__(name):
    # Spawned assignment workers import pipeline.models while their schemas
    # are still being initialized. Avoid importing the orchestrator eagerly.
    if name == "PipelineOrchestrator":
        from .orchestrator import PipelineOrchestrator
        return PipelineOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
