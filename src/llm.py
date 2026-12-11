"""Generate answers with a local Ollama model, grounded only in retrieved passages.

The model's output is filtered before it is shown: only numbered steps that
cite an existing passage ([1]..[n]) are kept, and they are renumbered. Steps
without a valid citation, and any other text (intros, notes, tips), are
dropped. If no cited step is left, the fixed NO_ANSWER message is returned.
generate_with_details() also returns the raw model output for evaluation.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

try:
    import ollama
except ImportError:  # handled in generate() with a clear message
    ollama = None

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT_PATH = ROOT / "prompts" / "system_prompt.txt"
CONFIG_PATH = ROOT / "config.yaml"

DEFAULT_MODEL = "llama3.2:3b"
NO_ANSWER = "I don't have verified information on that. Please ask the school nurse."

logger = logging.getLogger(__name__)

# A step line: "1. ...", "2) ...", "- ...", "* ...", "• ..."
_STEP_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(.*\S)\s*$")
_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class GenerationResult:
    """The answer shown to the user plus what was filtered, for evaluation."""

    answer: str          # filtered, renumbered steps, or NO_ANSWER
    raw: str             # the model's output, unchanged ("" if the model wasn't called)
    steps_kept: int
    steps_dropped: int   # numbered steps with no citation or a citation to a missing passage
    other_lines_dropped: int  # non-step text (intros, notes, tips)


class OllamaUnavailableError(RuntimeError):
    """Ollama is not running, the model is missing, or the client is not installed."""


def _setup_hint(model: str) -> str:
    return f"Start the Ollama app and run: ollama pull {model}"


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Return the llm section of config.yaml (model, temperature), with defaults."""
    cfg: dict = {}
    try:
        import yaml

        with open(path, encoding="utf-8") as f:
            cfg = (yaml.safe_load(f) or {}).get("llm") or {}
    except (OSError, ImportError):
        pass
    return {
        "model": cfg.get("model", DEFAULT_MODEL),
        "temperature": cfg.get("temperature", 0),
    }


def load_system_prompt(path: Path = SYSTEM_PROMPT_PATH) -> str:
    """Read the system prompt."""
    return path.read_text(encoding="utf-8").strip()


def format_passages(chunks: list[dict]) -> str:
    """Number the passages for citation: "[1] (source) text"."""
    return "\n\n".join(
        f"[{i}] ({c.get('source', 'unknown source')}) {c['text'].strip()}"
        for i, c in enumerate(chunks, start=1)
    )


def build_user_message(question: str, chunks: list[dict]) -> str:
    """The numbered passages, then the question."""
    return f"Passages:\n{format_passages(chunks)}\n\nQuestion: {question.strip()}"


def filter_steps(raw: str, n_passages: int) -> GenerationResult:
    """Keep only steps whose citations all point to passages 1..n_passages."""
    if raw.strip() == NO_ANSWER:
        return GenerationResult(NO_ANSWER, raw, 0, 0, 0)

    kept: list[str] = []
    dropped = other = 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        m = _STEP_RE.match(line)
        if not m:
            other += 1
            continue
        cited = [int(n) for n in _CITATION_RE.findall(m.group(1))]
        if cited and all(1 <= n <= n_passages for n in cited):
            kept.append(m.group(1))
        else:
            dropped += 1

    answer = "\n".join(f"{i}. {s}" for i, s in enumerate(kept, start=1)) if kept else NO_ANSWER
    return GenerationResult(answer, raw, len(kept), dropped, other)


def generate(question: str, chunks: list[dict]) -> str:
    """Answer the question from the chunks only; see generate_with_details()."""
    return generate_with_details(question, chunks).answer


def generate_with_details(question: str, chunks: list[dict]) -> GenerationResult:
    """Answer the question from the chunks only, using the Ollama model in config.yaml.

    Chunks have keys text, source, url, topic, section, score. With no chunks the
    fixed no-answer message is returned without calling the model. The answer
    keeps only cited steps (see filter_steps); the raw output is in .raw.
    Raises OllamaUnavailableError if Ollama is not running or the model is missing.
    """
    if not chunks:
        return GenerationResult(NO_ANSWER, "", 0, 0, 0)

    raw = _call_model(question, chunks)
    result = filter_steps(raw, len(chunks))
    if result.steps_dropped or result.other_lines_dropped:
        # Counts only: the dropped text is not logged.
        logger.warning(
            "dropped %d uncited step(s) and %d other line(s); kept %d step(s)",
            result.steps_dropped, result.other_lines_dropped, result.steps_kept,
        )
    return result


def _call_model(question: str, chunks: list[dict]) -> str:
    """Send the system prompt and numbered passages to Ollama; return the raw reply."""
    cfg = load_config()
    model = cfg["model"]
    if ollama is None:
        raise OllamaUnavailableError(
            f"The ollama Python package is not installed (pip install -r requirements.txt). "
            f"{_setup_hint(model)}"
        )

    messages = [
        {"role": "system", "content": load_system_prompt()},
        {"role": "user", "content": build_user_message(question, chunks)},
    ]
    try:
        response = ollama.chat(
            model=model,
            messages=messages,
            options={"temperature": cfg["temperature"]},
        )
    except ollama.ResponseError as e:
        if getattr(e, "status_code", None) == 404:
            raise OllamaUnavailableError(f"Model {model!r} is not installed. {_setup_hint(model)}") from e
        raise
    except (ConnectionError, OSError) as e:
        raise OllamaUnavailableError(f"Can't reach Ollama. {_setup_hint(model)}") from e
    except Exception as e:  # httpx.ConnectError and similar transport errors
        if "connect" in type(e).__name__.lower() or "connect" in str(e).lower():
            raise OllamaUnavailableError(f"Can't reach Ollama. {_setup_hint(model)}") from e
        raise

    return response["message"]["content"]
