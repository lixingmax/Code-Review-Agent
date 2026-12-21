"""Typed configuration. Loading settings does not contact any external service."""

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from dotenv import dotenv_values
from pydantic import (
    AliasChoices,
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings.sources.utils import parse_env_vars

PositiveInt = Annotated[int, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]


class _SafeDotEnvSource(DotEnvSettingsSource):
    def _read_env_file(self, file_path: Path) -> Mapping[str, str | None]:
        with file_path.open(encoding="utf-8", errors="replace") as stream:
            values = dotenv_values(stream=stream)
        return parse_env_vars(
            values, self.case_sensitive, self.env_ignore_empty, self.env_parse_none_str
        )


class FilterConfig(BaseModel):
    """User preferences; sensitive-path blocking belongs to the mandatory filter."""

    model_config = ConfigDict(extra="forbid")
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    max_diff_chars: PositiveInt = 100_000
    skip_docs: bool = True
    skip_tests: bool = True


class MCPServerConfig(BaseModel):
    """Connection description only, with an explicit tool allowlist."""

    model_config = ConfigDict(extra="forbid")
    transport: Literal["stdio", "streamable_http"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, SecretStr] = Field(default_factory=dict, repr=False)
    url: AnyHttpUrl | None = None
    allowed_tools: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(default=15, gt=0, le=15)

    @model_validator(mode="after")
    def validate_transport(self) -> Self:
        if self.transport == "stdio":
            if not self.command or not self.command.strip() or self.url is not None:
                raise ValueError("stdio requires a command and must not specify a URL")
        elif self.url is None or self.command is not None or self.args or self.env:
            raise ValueError("streamable_http requires a URL and no stdio options")
        return self


class Settings(BaseSettings):
    """Environment-backed settings; use load_config() to include a TOML file."""

    model_config = SettingsConfigDict(
        env_prefix="REVIEW_AGENT_",
        env_nested_delimiter="__",
        # load_config supplies the tolerant dotenv source after the standard sources are built.
        env_file=None,
        env_file_encoding="utf-8",
        populate_by_name=True,
        extra="forbid",
        hide_input_in_errors=True,
    )

    llm_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("LLM_API_KEY", "llm_api_key"), repr=False
    )
    llm_base_url: AnyHttpUrl = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("LLM_BASE_URL", "llm_base_url"),
    )
    llm_provider: str = Field(
        default="openai_compat", validation_alias=AliasChoices("LLM_PROVIDER", "llm_provider")
    )
    llm_model: str = Field(default="", validation_alias=AliasChoices("LLM_MODEL", "llm_model"))
    llm_fast_model: str = Field(
        default="", validation_alias=AliasChoices("LLM_FAST_MODEL", "llm_fast_model")
    )
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    github_token: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GITHUB_TOKEN", "github_token"), repr=False
    )
    max_tokens_budget: NonNegativeInt = 0
    max_review_passes: PositiveInt = 2
    trace_enabled: bool = True
    trace_dir: Path = Path(".review-agent/runs")
    trace_max_event_bytes: int = Field(default=262144, ge=2048)
    max_rounds: PositiveInt = 12
    context_window: PositiveInt = 128_000
    max_completion_tokens: PositiveInt = 8192
    max_concurrency: PositiveInt = 4
    enable_static_scan: bool = True
    enable_critic: bool = True
    filters: FilterConfig = Field(default_factory=FilterConfig)
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)

    @field_validator("llm_api_key", "github_token", mode="before")
    @classmethod
    def empty_secret_is_unset(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    def aux_model_options(self) -> dict[str, Any]:
        """Return optional fast-model override kwargs for non-reviewer auxiliary calls."""
        fast = self.llm_fast_model.strip()
        return {"model": fast} if fast else {}


def load_config(
    config_path: str | Path | None = None,
    *,
    env_file: str | Path | None = ".env",
) -> Settings:
    """Load env > dotenv > TOML > defaults; an explicit missing TOML is an error.

    Without a path, review_agent.toml in the current directory is optional.
    Pass env_file=None to disable dotenv loading (useful for offline tests).
    """
    path = Path(config_path) if config_path is not None else Path("review_agent.toml")
    data: dict[str, Any] = {}
    if config_path is not None or path.exists():
        with path.open(encoding="utf-8", errors="replace") as stream:
            data = tomllib.loads(stream.read())

    class FileSettings(Settings):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return (
                init_settings,
                env_settings,
                _SafeDotEnvSource(settings_cls, env_file=env_file),
                InitSettingsSource(settings_cls, init_kwargs=data),
                file_secret_settings,
            )

    return FileSettings()
