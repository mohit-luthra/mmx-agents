from mmx.llm.providers import PROVIDERS, ProviderReply, raise_for


class Anthropic:
    name = "anthropic"
    default_model = "claude-haiku-5-5"  # override with MMX_LLM_MODEL

    def configured(self, s):
        return bool(s.anthropic_api_key)

    def chat(self, client, s, model, messages, json_mode):
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        if json_mode:
            system += "\n\nRespond with a single JSON object and nothing else."
        body = {"model": model, "max_tokens": 1500, "temperature": s.llm_temperature, "system": system,
                "messages": [m.model_dump() for m in messages if m.role != "system"]}
        resp = client.post("https://api.anthropic.com/v1/messages", json=body,
                           headers={"x-api-key": s.anthropic_api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        raise_for(resp)
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage") or {}
        return ProviderReply(text, u.get("input_tokens"), u.get("output_tokens"))


PROVIDERS.add("anthropic", Anthropic())
