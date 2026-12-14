"""LLM providers. One file per provider; add a provider by adding a file."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx

from mmx.contracts.llm import ChatMessage
from mmx.core.config import Settings
from mmx.core.registry import Registry


@dataclass
class ProviderReply:
    text: str
    tokens_in: int | None = None
    tokens_out: int | None = None


class RateLimited(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__(f"rate limited; retry after {retry_after}s")
        self.retry_after = retry_after


class Provider(Protocol):
    name: str
    default_model: str

    def configured(self, s: Settings) -> bool: ...

    def chat(self, client: httpx.Client, s: Settings, model: str, messages: list[ChatMessage], json_mode: bool) -> ProviderReply: ...


PROVIDERS: Registry[Provider] = Registry("llm provider")


def raise_for(resp: httpx.Response) -> None:
    if resp.status_code == 429:
        ra = resp.headers.get("retry-after")
        raise RateLimited(float(ra) if ra and ra.replace(".", "", 1).isdigit() else 2.0)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")


def openai_compatible_chat(client: httpx.Client, url: str, key: str | None, model: str,
                           messages: list[ChatMessage], json_mode: bool, temperature: float) -> ProviderReply:
    body = {"model": model, "temperature": temperature, "messages": [m.model_dump() for m in messages]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    resp = client.post(url, json=body, headers=headers)
    raise_for(resp)
    data = resp.json()
    usage = data.get("usage") or {}
    return ProviderReply(data["choices"][0]["message"]["content"] or "", usage.get("prompt_tokens"), usage.get("completion_tokens"))
