"""Search-only context for every chunk, written by an LLM that reads the whole transcript (v7d, DECISIONS.md P1-31).

A passage often does not name what it is about: the subject is in the analyst's question or earlier in the talk
("We don't have anything at the moment" answers a question about a new chip for China). One sentence of context per
chunk, stored in chunks.context, lets full-text search and vectors find it. The context is never shown to the answer
model or quoted: it is not his words.

The transcript is sent once per chunk behind a prompt-cache breakpoint, so after the first chunk of a transcript the
rest read it from the cache. Contexts are saved per transcript as they arrive: a rerun only writes the missing ones.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from echo.chunking.fixed import Chunk
from echo.llm import LLM
from echo.models import Event
from echo.text.models import Turn

PROMPTS = Path(__file__).parent.parent / "answer" / "prompts"


class ChunkContext(BaseModel):
    context: str  # one or two sentences; only what the transcript says


class CacheMiss(RuntimeError):
    pass


class OverBudget(RuntimeError):
    pass


def context_base(chunker: str) -> str:
    """The corpus a chunker's contexts belong to: without +ctx and without the v5b label, because adding
    events changes no chunk of an event already in (P1-48). fixed-100-15+ctx+v5b → fixed-100-15."""
    return chunker.replace("+v5b", "").removesuffix("+ctx")


def key(c: Chunk) -> str:
    """Chunk position within its source, the same in every corpus built with the same chunking."""
    return f"{c.turn_index}:{c.ordinal}"


def path(data_dir: Path, source_sha256: str, base_chunker: str, prompt_version: str) -> Path:
    return data_dir / "derived" / "contexts" / f"{source_sha256}.{base_chunker}.{prompt_version}.json"


def load(data_dir: Path, source_sha256: str, base_chunker: str, prompt_version: str) -> dict[str, str]:
    p = path(data_dir, source_sha256, base_chunker, prompt_version)
    return json.loads(p.read_text(encoding="utf-8"))["contexts"] if p.exists() else {}


def document(event: Event, turns: list[Turn]) -> str:
    """The whole transcript, every speaker included: the analysts' questions are context too."""
    head = f"Event: {event.title} ({event.date}, {event.kind})"
    return head + "\n\n" + "\n\n".join(f"[{t.speaker_id}] {t.text}" for t in turns)


def write_contexts(llm: LLM, data_dir: Path, event: Event, turns: list[Turn], chunks: list[Chunk], *, model: str,
                   prompt_version: str = "context_v1", concurrency: int = 4, budget_usd: float | None = None,
                   run_id: str | None = None) -> dict:
    """Write the missing contexts of one source's chunks. Returns {written, failed, cost_usd, cache_read_tokens}.
    The first chunk runs alone (it writes the cache); the second must read it, or CacheMiss is raised before
    the rest are paid for at the full price. budget_usd: stop once llm.spent_usd passes it (OverBudget)."""
    shas = {c.source_sha256 for c in chunks}
    if len(shas) != 1:
        raise ValueError("write_contexts takes the chunks of one source")
    sha = shas.pop()
    base = context_base(chunks[0].chunker)
    out = path(data_dir, sha, base, prompt_version)
    done = load(data_dir, sha, base, prompt_version)
    todo = [c for c in chunks if key(c) not in done]
    doc = document(event, turns)
    system = (PROMPTS / f"{prompt_version}.md").read_text(encoding="utf-8")
    lock = threading.Lock()
    stats = {"written": 0, "failed": 0, "cost_usd": 0.0, "cache_read_tokens": 0}

    def save() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"event_id": event.id, "source_sha256": sha, "base_chunker": base,
                                   "prompt_version": prompt_version, "model": model, "contexts": done},
                                  ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(out)

    def one(c: Chunk) -> int:
        if budget_usd is not None and llm.spent_usd > budget_usd:
            raise OverBudget(f"spent US${llm.spent_usd:.3f}, over the US${budget_usd:.2f} budget")
        messages = [{"role": "user", "content": [
            {"type": "text", "text": f"<transcript>\n{doc}\n</transcript>", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": f"<passage>\n{c.text}\n</passage>\n\nWrite the context for this passage."},
        ]}]
        log_input = {"transcript_sha256": sha, "transcript_chars": len(doc), "chunk": key(c), "passage": c.text}
        try:
            r = llm.call(purpose="context", model=model, prompt_version=prompt_version, system=system,
                         messages=messages, schema=ChunkContext, max_tokens=300, effort="low", run_id=run_id,
                         log_input=log_input)
        except Exception:  # logged in llm_calls; a rerun writes it
            with lock:
                stats["failed"] += 1
            return 0
        with lock:
            done[key(c)] = r.output.context.strip()
            stats["written"] += 1
            stats["cost_usd"] += r.cost_usd
            stats["cache_read_tokens"] += r.cache_read_tokens
            save()
        return r.cache_read_tokens

    first, rest = todo[:2], todo[2:]
    if first:
        one(first[0])
    if len(first) == 2 and one(first[1]) == 0 and stats["written"] == 2:
        raise CacheMiss(f"{event.id}: the second call read nothing from the cache")
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, rest))
    return stats
