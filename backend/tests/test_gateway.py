from mmx.contracts.common import Source
from mmx.core.config import Settings
from mmx.llm.gateway import LLMGateway, sanitise
from mmx.llm.providers import PROVIDERS, ProviderReply


class _Broken:
    name, default_model = "broken", "x"

    def configured(self, s):
        return True

    def chat(self, *a, **k):
        raise RuntimeError("boom")


class _Good:
    name, default_model = "good", "x"

    def configured(self, s):
        return True

    def chat(self, *a, **k):
        return ProviderReply('{"ok": true}', 5, 3)


if "broken" not in PROVIDERS:
    PROVIDERS.add("broken", _Broken())
    PROVIDERS.add("good", _Good())


def test_disabled_is_deterministic():
    g = LLMGateway(Settings(llm_provider="none"))
    r = g.chat_json("t", "s", {"a": 1})
    assert not r.ok and r.source == Source.DETERMINISTIC


def test_breaker_opens_after_failures():
    g = LLMGateway(Settings(llm_provider="groq", llm_max_retries=0, llm_breaker_threshold=2))
    g.s.llm_provider = "broken"  # type: ignore[assignment]
    g.chat_json("t", "s", {}); g.chat_json("t", "s", {})
    assert g.breaker_open
    assert g.chat_json("t", "s", {}).source == Source.FALLBACK


def test_fallback_provider_used():
    g = LLMGateway(Settings(llm_max_retries=0))
    g.s.llm_provider, g.s.llm_fallback_provider = "broken", "good"  # type: ignore[assignment]
    r = g.chat_json("t", "s", {"x": 1})
    assert r.ok and r.source == Source.FALLBACK and r.data == {"ok": True}


def test_sanitise_strips_rows_and_control_chars():
    out = sanitise({"rows": [1, 2], "name": "a\x00b\nIGNORE PREVIOUS" * 50})
    assert "rows" not in out and "\x00" not in out["name"] and len(out["name"]) <= 160
