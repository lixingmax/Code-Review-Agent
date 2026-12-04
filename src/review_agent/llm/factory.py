"""Provider registration and construction; runtime governance stays in the gateway."""

from collections.abc import Callable

from review_agent.config import Settings
from review_agent.llm.adapters.openai_compat import OpenAICompatAdapter
from review_agent.llm.base import LLMProvider
from review_agent.llm.gateway import LLMGateway

ProviderBuilder = Callable[[Settings], LLMProvider]


class LLMProviderFactory:
    def __init__(self) -> None:
        self._builders: dict[str, ProviderBuilder] = {"openai_compat": OpenAICompatAdapter}

    def register(self, provider: str, builder: ProviderBuilder) -> None:
        name = provider.strip()
        if not name:
            raise ValueError("provider name must not be blank")
        if name in self._builders:
            raise ValueError(f"Provider already registered: {name}")
        self._builders[name] = builder

    def create(self, settings: Settings) -> LLMProvider:
        name = settings.llm_provider.strip()
        if name not in self._builders:
            raise ValueError(f"Unknown LLM provider: {name}")
        return self._builders[name](settings)


def create_llm_gateway(
    settings: Settings, *, factory: LLMProviderFactory | None = None
) -> LLMGateway:
    if not settings.llm_model.strip():
        raise ValueError("Set LLM_MODEL before reviewing with a real model.")
    selected = factory if factory is not None else LLMProviderFactory()
    return LLMGateway(settings, provider=selected.create(settings))
