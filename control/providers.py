"""Server-side LangChain chat provider integrations."""

import os

from cryptography.fernet import Fernet

PROVIDERS = ("openai", "gemini", "anthropic")


def cipher() -> Fernet:
    value = os.getenv("KEY_ENCRYPTION_KEY")
    if not value:
        raise RuntimeError("KEY_ENCRYPTION_KEY is required")
    return Fernet(value.encode())


def make_model(provider: str, key: str):
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        options = {"base_url": os.environ["OPENAI_BASE_URL"]} if os.getenv("OPENAI_BASE_URL") else {}
        model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), api_key=key, **options)
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        model = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
                                       google_api_key=key)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        model = ChatAnthropic(model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"), api_key=key)
    else:
        raise ValueError("Unsupported provider")
    return model


def chat(provider: str, key: str, prompt: str) -> str:
    return str(make_model(provider, key).invoke(prompt).content)
