"""LLM gateway: the only way any agent talks to an LLM.

Order of defences: egress policy -> circuit breaker -> replay cache (only if
enabled) -> primary provider with retry/backoff -> fallback provider ->
deterministic fallback by the caller. Every call is audited per run.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

import httpx

from mmx.contracts.common import Source
from mmx.contracts.llm import ChatMessage, GatewayStatus, LLMResult, ProviderStatus
from mmx.core.config import Settings, get_settings
from mmx.core.hashing import hash_obj
from mmx.core.logging import get_logger
from mmx.core.registry import discover
from mmx.core.storage import atomic_write_text, get_store
from mmx.llm.providers import PROVIDERS, RateLimited

log = get_logger(__name__)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_MAX_STR = 160


def sanitise(obj: Any) -> Any:
    """Data is untrusted input: strip control chars, cap lengths, drop raw rows."""
    if isinstance(obj, dict):
        return {str(k)[:60]: sanitise(v) for k, v in obj.items() if k not in ("rows", "values", "before", "after")}
    if isinstance(obj, list):
        return [sanitise(v) for v in obj[:40]]
    if isinstance(obj, str):
        return _CONTROL.sub(" ", obj)[:_MAX_STR]
    return obj


def _extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        val = json.loads(text[start: end + 1])
        return val if isinstance(val, dict) else None
    except json.JSONDecodeError:
        return None


class LLMGateway:
    def __init__(self, settings: Settings | None = None) -> None:
        discover("mmx.llm.providers")
        self.s = settings or get_settings()
        self._lock = threading.Lock()
        self.failures = 0
        self.calls = 0
        self.breaker_open = False

    # ---------------------------------------------------------------- status
    def _model_for(self, provider: str, override: str) -> str:
        if provider == "none":
            return ""
        return override or PROVIDERS.get(provider).default_model

    def available(self) -> bool:
        p = self.s.llm_provider
        return (p != "none" and p in PROVIDERS and PROVIDERS.get(p).configured(self.s)
                and self.s.llm_egress != "off" and not self.breaker_open)

    def status(self) -> GatewayStatus:
        return GatewayStatus(
            active_provider=self.s.llm_provider, active_model=self._model_for(self.s.llm_provider, self.s.llm_model),
            fallback_provider=self.s.llm_fallback_provider, egress=self.s.llm_egress, replay_cache=self.s.llm_replay_cache,
            breaker_open=self.breaker_open, consecutive_failures=self.failures, calls_this_session=self.calls,
            providers=[ProviderStatus(name=n, configured=p.configured(self.s), model=p.default_model,
                                      is_active=n == self.s.llm_provider, is_fallback=n == self.s.llm_fallback_provider)
                       for n, p in PROVIDERS.items()],
        )

    def reset_breaker(self) -> None:
        with self._lock:
            self.breaker_open, self.failures = False, 0

    def configure(self, provider: str | None = None, model: str | None = None, egress: str | None = None) -> None:
        if provider is not None:
            if provider != "none" and provider not in PROVIDERS:
                raise ValueError(f"Unknown provider '{provider}'")
            self.s.llm_provider = provider  # type: ignore[assignment]
        if model is not None:
            self.s.llm_model = model
        if egress is not None:
            self.s.llm_egress = egress  # type: ignore[assignment]
        self.reset_breaker()

    # ---------------------------------------------------------------- calls
    def _client(self) -> httpx.Client:
        verify: bool | str = self.s.llm_ca_bundle or self.s.llm_verify_ssl
        return httpx.Client(timeout=self.s.llm_timeout_s, verify=verify)

    def _call_provider(self, name: str, model: str, messages: list[ChatMessage], json_mode: bool) -> LLMResult:
        prov = PROVIDERS.get(name)
        if not prov.configured(self.s):
            return LLMResult(ok=False, provider=name, model=model, error=f"{name} is not configured (missing API key)")
        t0 = time.perf_counter()
        last = ""
        for attempt in range(self.s.llm_max_retries + 1):
            try:
                with self._client() as client:
                    reply = prov.chat(client, self.s, model, messages, json_mode)
                data = _extract_json(reply.text) if json_mode else None
                if json_mode and data is None:
                    last = "model did not return valid JSON"
                    messages = messages + [ChatMessage(role="user", content="Return only one valid JSON object.")]
                    continue
                return LLMResult(ok=True, text=reply.text, data=data, provider=name, model=model, source=Source.LIVE,
                                 latency_ms=int((time.perf_counter() - t0) * 1000), tokens_in=reply.tokens_in, tokens_out=reply.tokens_out)
            except RateLimited as rl:
                last = str(rl)
                time.sleep(min(rl.retry_after, 8.0))
            except Exception as exc:  # network, HTTP, SSL: retry with backoff
                last = f"{type(exc).__name__}: {exc}"
                time.sleep(0.5 * (2**attempt))
        return LLMResult(ok=False, provider=name, model=model, latency_ms=int((time.perf_counter() - t0) * 1000), error=last)

    def chat_json(self, purpose: str, system: str, payload: dict[str, Any], run_id: str | None = None) -> LLMResult:
        s = self.s
        if s.llm_egress == "off" or s.llm_provider == "none":
            return LLMResult(ok=False, source=Source.DETERMINISTIC, error="LLM disabled (provider none or egress off)")
        if self.breaker_open:
            return LLMResult(ok=False, source=Source.FALLBACK, error="Circuit breaker open after repeated failures")
        clean = sanitise(payload)
        if s.llm_egress == "stats":
            clean = {k: v for k, v in clean.items() if k in ("stage", "counts", "summary")}
        messages = [ChatMessage(role="system", content=system),
                    ChatMessage(role="user", content=json.dumps(clean, default=str))]
        key = hash_obj([purpose, s.llm_provider, s.llm_model, system, clean])
        cache_file = s.cache_dir / f"{key}.json"

        if s.llm_replay_cache and cache_file.exists():
            res = LLMResult.model_validate_json(cache_file.read_text(encoding="utf-8"))
            res.source = Source.REPLAY
            self._audit(run_id, purpose, clean, res)
            return res

        res = self._call_provider(s.llm_provider, self._model_for(s.llm_provider, s.llm_model), messages, True)
        if not res.ok and s.llm_fallback_provider not in ("none", s.llm_provider):
            fb = self._call_provider(s.llm_fallback_provider, self._model_for(s.llm_fallback_provider, s.llm_fallback_model), messages, True)
            if fb.ok:
                fb.source = Source.FALLBACK
                res = fb
        with self._lock:
            self.calls += 1
            if res.ok:
                self.failures = 0
            else:
                self.failures += 1
                if self.failures >= s.llm_breaker_threshold:
                    self.breaker_open = True
                    log.warning("LLM circuit breaker opened after %d failures", self.failures)
        if res.ok:
            atomic_write_text(cache_file, res.model_dump_json())
        self._audit(run_id, purpose, clean, res)
        return res

    def _audit(self, run_id: str | None, purpose: str, payload: dict[str, Any], res: LLMResult) -> None:
        if not run_id:
            return
        get_store().append_jsonl(run_id, "llm_audit.jsonl", {
            "purpose": purpose, "provider": res.provider, "model": res.model, "source": res.source.value, "ok": res.ok,
            "latency_ms": res.latency_ms, "tokens_in": res.tokens_in, "tokens_out": res.tokens_out,
            "payload": payload, "response": res.data if res.data is not None else res.text[:2000], "error": res.error,
        })

    def test_connection(self) -> LLMResult:
        return self.chat_json("connection_test", "You are a health check. Reply with JSON.", {"stage": "health", "summary": 'Reply {"ok": true}'})


_gateway: LLMGateway | None = None


def get_gateway() -> LLMGateway:
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway
