from mmx.llm.providers import PROVIDERS, openai_compatible_chat


class OpenAI:
    name = "openai"
    default_model = "gpt-4o-mini"  # override with MMX_LLM_MODEL

    def configured(self, s):
        return bool(s.openai_api_key)

    def chat(self, client, s, model, messages, json_mode):
        return openai_compatible_chat(client, "https://api.openai.com/v1/chat/completions", s.openai_api_key, model, messages, json_mode, s.llm_temperature)


PROVIDERS.add("openai", OpenAI())
