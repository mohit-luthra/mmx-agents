from mmx.llm.providers import PROVIDERS, openai_compatible_chat


class Groq:
    name = "groq"
    default_model = "openai/gpt-oss-120b"  # check console limits; override with MMX_LLM_MODEL

    def configured(self, s):
        return bool(s.groq_api_key)

    def chat(self, client, s, model, messages, json_mode):
        return openai_compatible_chat(client, "https://api.groq.com/openai/v1/chat/completions", s.groq_api_key, model, messages, json_mode, s.llm_temperature)


PROVIDERS.add("groq", Groq())
