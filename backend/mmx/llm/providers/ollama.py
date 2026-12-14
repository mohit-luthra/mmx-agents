from mmx.llm.providers import PROVIDERS, openai_compatible_chat


class Ollama:
    """Local models: nothing leaves the machine. Use for llm_egress=off-equivalent privacy with an LLM."""

    name = "ollama"
    default_model = "llama3.1"

    def configured(self, s):
        return bool(s.ollama_base_url)

    def chat(self, client, s, model, messages, json_mode):
        return openai_compatible_chat(client, s.ollama_base_url.rstrip("/") + "/v1/chat/completions", None, model, messages, json_mode, s.llm_temperature)


PROVIDERS.add("ollama", Ollama())
