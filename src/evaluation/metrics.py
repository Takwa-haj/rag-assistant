"""Mesure des appels LLM, des tokens et de la durée (RAG classique et Agentic RAG)."""
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass


@dataclass
class Metrics:
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return {**asdict(self), "total_tokens": self.input_tokens + self.output_tokens}


_current: ContextVar[Metrics | None] = ContextVar("metrics", default=None)


@contextmanager
def measure():
    """Collecte les métriques de tous les appels LLM faits dans le bloc."""
    metrics = Metrics()
    token = _current.set(metrics)
    start = time.perf_counter()
    try:
        yield metrics
    finally:
        metrics.duration_s = round(time.perf_counter() - start, 3)
        _current.reset(token)


def record_usage(response) -> None:
    """À appeler après chaque réponse du LLM. Sans effet hors d'un bloc measure()."""
    metrics = _current.get()
    if metrics is None:
        return
    metrics.llm_calls += 1
    usage = getattr(response, "usage", None)
    if usage:
        metrics.input_tokens += usage.prompt_tokens or 0
        metrics.output_tokens += usage.completion_tokens or 0
        return
    usage = getattr(response, "usage_metadata", None)  # réponses LangChain
    if usage:
        metrics.input_tokens += usage.get("input_tokens", 0)
        metrics.output_tokens += usage.get("output_tokens", 0)
