"""BioCache-compatible streaming evaluation surface for LiveVLM."""

from .common import BUDGET_TIERS, Budget, StageTimer, recursive_nbytes
from .livevlm_adapter import LiveVLMStreamAdapter, TimestampedFrame
from .schema import BenchmarkQuery, BenchmarkSample, load_benchmark

__all__ = [
    "BUDGET_TIERS",
    "BenchmarkQuery",
    "BenchmarkSample",
    "Budget",
    "LiveVLMStreamAdapter",
    "StageTimer",
    "TimestampedFrame",
    "load_benchmark",
    "recursive_nbytes",
]


def __getattr__(name):
    if name in {"QwenStreamAdapter", "StreamConfig"}:
        from .qwen_stream import QwenStreamAdapter, StreamConfig
        return {"QwenStreamAdapter": QwenStreamAdapter, "StreamConfig": StreamConfig}[name]
    raise AttributeError(name)


__all__ += ["QwenStreamAdapter", "StreamConfig"]
