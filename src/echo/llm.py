"""The only place in ECHO that calls an LLM (DECISIONS.md P1-08; CI checks no other module imports a provider SDK).

Every call, failed ones included, writes one row to llm_calls: purpose, model, prompt version, input,
output, tokens, latency and cost (O2 KR4).
Models are named "provider:model", e.g. "anthropic:claude-haiku-5-5".
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Protocol

import yaml
from psycopg.types.json import Jsonb
from pydantic import BaseModel

PRICES_FILE = Path(__file__).resolve().parents[2] / "config" / "prices.yaml"


class LLMError(RuntimeError):
    pass


class Completion(BaseModel):
    output: Any
    cost_usd: float
    cache_read_tokens: int = 0  # lets a caller check its prompt cache is being hit (P1-31)


class Reply(BaseModel):
    output: Any  # a schema instance, or text
    input_tokens: int  # uncached input only (Anthropic's usage semantics)
    output_tokens: int
    cache_write_tokens: int = 0  # prompt caching (P1-31)
    cache_read_tokens: int = 0


class Backend(Protocol):
    def call(self, model: str, system: str, messages: list[dict], schema: type[BaseModel] | None,
             max_tokens: int, effort: str | None) -> Reply: ...


class AnthropicBackend:
    def __init__(self) -> None:
        import anthropic

        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or an `ant auth login` profile

    def call(self, model, system, messages, schema, max_tokens, effort):
        kw: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": messages}
        if system:
            kw["system"] = system
        if effort:
            kw["output_config"] = {"effort": effort}
        if schema is not None:
            r = self.client.messages.parse(output_format=schema, **kw)
            if r.parsed_output is None:
                raise LLMError(f"no parsed output (stop_reason={r.stop_reason})")
            out: Any = r.parsed_output
        else:
            r = self.client.messages.create(**kw)
            out = "".join(b.text for b in r.content if b.type == "text")
        u = r.usage
        return Reply(output=out, input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                     cache_write_tokens=getattr(u, "cache_creation_input_tokens", None) or 0,
                     cache_read_tokens=getattr(u, "cache_read_input_tokens", None) or 0)


class OpenAIBackend:
    def __init__(self) -> None:
        import openai

        self.client = openai.OpenAI()  # OPENAI_API_KEY

    def call(self, model, system, messages, schema, max_tokens, effort):
        kw: dict[str, Any] = {"model": model, "input": messages, "max_output_tokens": max_tokens}
        if system:
            kw["instructions"] = system
        if effort:
            kw["reasoning"] = {"effort": effort}
        if schema is not None:
            r = self.client.responses.parse(text_format=schema, **kw)
            if r.output_parsed is None:
                raise LLMError(f"no parsed output (status={r.status})")
            out: Any = r.output_parsed
        else:
            r = self.client.responses.create(**kw)
            out = r.output_text
        return Reply(output=out, input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens)


def load_prices(path: Path = PRICES_FILE) -> dict[str, dict[str, float]]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


Sink = Callable[[dict], None]


class DbSink:
    """Writes llm_calls rows. One connection shared by threads, so writes are serialised."""

    def __init__(self, conn) -> None:
        self.conn, self.lock = conn, threading.Lock()

    def __call__(self, row: dict) -> None:
        row = {**row, "input": Jsonb(row["input"]), "output": Jsonb(row["output"])}
        with self.lock:
            self.conn.execute(
                "INSERT INTO llm_calls (purpose, model, prompt_version, run_id, input, output, input_tokens,"
                " output_tokens, cache_write_tokens, cache_read_tokens, latency_ms, cost_usd, error) VALUES"
                " (%(purpose)s, %(model)s, %(prompt_version)s, %(run_id)s, %(input)s, %(output)s, %(input_tokens)s,"
                " %(output_tokens)s, %(cache_write_tokens)s, %(cache_read_tokens)s, %(latency_ms)s, %(cost_usd)s,"
                " %(error)s)",
                {"cache_write_tokens": 0, "cache_read_tokens": 0, **row},
            )
            self.conn.commit()


class LLM:
    def __init__(self, sink: Sink, backends: dict[str, Backend] | None = None, prices: dict | None = None,
                 observe: Callable[..., Any] | None = None) -> None:
        """observe: optional factory of context managers, one per call (used by evals to send calls to Langfuse,
        DECISIONS P1-13). It gets purpose, model, input and params; what it yields gets .update(...)."""
        self.sink = sink
        self.observe = observe
        self._backends = backends or {}
        self.prices = load_prices() if prices is None else prices
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def _backend(self, provider: str) -> Backend:
        if provider not in self._backends:
            factories = {"anthropic": AnthropicBackend, "openai": OpenAIBackend}
            if provider not in factories:
                raise LLMError(f"unknown provider {provider!r}")
            self._backends[provider] = factories[provider]()
        return self._backends[provider]

    def cost(self, model: str, input_tokens: int, output_tokens: int, cache_write_tokens: int = 0,
             cache_read_tokens: int = 0) -> float:
        """Prices are US$ per million tokens. Cached tokens need the model's cache prices: a model without them
        raises, so a cost is never silently wrong (KR4)."""
        p = self.prices[model]
        usd = input_tokens * p["input"] + output_tokens * p["output"]
        if cache_write_tokens or cache_read_tokens:
            if "cache_write" not in p or "cache_read" not in p:
                raise LLMError(f"{model} returned cached tokens but has no cache prices in config/prices.yaml")
            usd += cache_write_tokens * p["cache_write"] + cache_read_tokens * p["cache_read"]
        return usd / 1_000_000

    def complete(self, **kw):
        """The model's output (a schema instance, or text). See call()."""
        return self.call(**kw).output

    def call(self, *, purpose: str, model: str, prompt_version: str, messages: list[dict], system: str = "",
             schema: type[BaseModel] | None = None, max_tokens: int = 4000, effort: str | None = None,
             run_id: str | None = None, log_input: dict | None = None) -> Completion:
        """One logged model call. cost_usd is this call's own cost: spent_usd is shared by every caller
        of this object, including concurrent ones, so a difference of it is not one caller's cost (DEBT D-022).
        log_input: what llm_calls stores as the input instead of the messages, e.g. a transcript's sha256 in place
        of the whole transcript (P1-31)."""
        if model not in self.prices:
            raise LLMError(f"{model} has no price in config/prices.yaml; add it before calling the model")
        provider, _, name = model.partition(":")
        row: dict[str, Any] = {
            "purpose": purpose, "model": model, "prompt_version": prompt_version, "run_id": run_id,
            "input": {"system": system, "messages": messages if log_input is None else log_input,
                      "schema": schema.__name__ if schema else None},
            "output": None, "input_tokens": None, "output_tokens": None, "cost_usd": None, "error": None,
        }
        params = {"max_tokens": max_tokens, "effort": effort, "prompt_version": prompt_version}
        obs = self.observe(purpose=purpose, model=model, input=row["input"], params=params) if self.observe else nullcontext()
        with obs as o:
            t0 = time.monotonic()
            try:
                reply = self._backend(provider).call(name, system, messages, schema, max_tokens, effort)
            except Exception as e:
                row.update(latency_ms=int((time.monotonic() - t0) * 1000), error=f"{type(e).__name__}: {e}"[:2000])
                self.sink(row)
                if o is not None:
                    o.update(level="ERROR", status_message=row["error"])
                raise
            try:
                cost = self.cost(model, reply.input_tokens, reply.output_tokens, reply.cache_write_tokens,
                                 reply.cache_read_tokens)
            except LLMError as e:
                row.update(latency_ms=int((time.monotonic() - t0) * 1000), input_tokens=reply.input_tokens,
                           output_tokens=reply.output_tokens, cache_write_tokens=reply.cache_write_tokens,
                           cache_read_tokens=reply.cache_read_tokens, error=str(e))
                self.sink(row)
                raise
            out = reply.output.model_dump() if isinstance(reply.output, BaseModel) else reply.output
            row.update(latency_ms=int((time.monotonic() - t0) * 1000), output=out, input_tokens=reply.input_tokens,
                       output_tokens=reply.output_tokens, cache_write_tokens=reply.cache_write_tokens,
                       cache_read_tokens=reply.cache_read_tokens, cost_usd=round(cost, 6))
            self.sink(row)
            if o is not None:
                o.update(output=out, usage_details={"input": reply.input_tokens, "output": reply.output_tokens},
                         cost_details={"total": cost})
        with self._lock:
            self.spent_usd += cost
        return Completion(output=reply.output, cost_usd=cost, cache_read_tokens=reply.cache_read_tokens)

    async def acomplete(self, **kw):
        return await asyncio.to_thread(self.complete, **kw)
