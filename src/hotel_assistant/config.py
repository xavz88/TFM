"""Validated application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from environment variables and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        validate_default=True,
    )

    use_rag: bool = True
    use_old_messages: bool = False
    test_mode: bool = False
    test_phone: str = "+34667777777"
    database_path: Path = Path("data/hotel_assistant.sqlite3")
    official_source_path: Path = Path("data/official_hotel_info.md")
    base_model_path: Path | None = None
    finetuned_model_path: Path | None = None
    embedding_model_path: Path | None = None
    llm_hf_repo_id: str | None = None
    llm_hf_filename: str | None = None
    llm_hf_cache_dir: str | None = None
    # The agent prompt alone is about 3.2k tokens, so 4096 leaves too little room.
    llm_context_size: int = Field(default=8192, gt=0)
    llm_device: Literal["cpu", "gpu"] = "cpu"
    llm_gpu_layers: int = Field(default=-1, ge=-1)
    llm_batch_size: int = Field(default=512, gt=0)
    llm_verbose: bool = False
    llm_f16_kv: bool = True
    llm_temperature: float = Field(default=0.1, ge=0, le=2, allow_inf_nan=False)
    llm_max_tokens: int = Field(default=0, ge=0)
    llm_repeat_penalty: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    llm_top_p: float = Field(default=0.95, gt=0, le=1, allow_inf_nan=False)
    twilio_account_sid: str | None = None
    twilio_auth_token: SecretStr | None = None
    twilio_whatsapp_from: str | None = None
    cloudbeds_base_url: str | None = None
    cloudbeds_api_key: SecretStr | None = None
    cloudbeds_property_id: str | None = None
    public_base_url: str | None = None
    front_desk_contact: str | None = None
    # Public booking engine where guests make new reservations; the assistant cannot book.
    booking_engine_url: str | None = None
    # Supplement per night for a third guest sleeping on an extra bed in a double room.
    extra_bed_adult_price_per_night: float = Field(default=50.0, ge=0, allow_inf_nan=False)
    extra_bed_child_price_per_night: float = Field(default=25.0, ge=0, allow_inf_nan=False)
    message_buffer_seconds: float = 6.0
    host: str = "0.0.0.0"
    port: int = 8000
    trusted_proxy_ips: str = "127.0.0.1"
    request_timeout_seconds: float = 15.0
    embedding_dimensions: int = 384

    @field_validator("llm_hf_repo_id", "llm_hf_filename", "llm_hf_cache_dir")
    @classmethod
    def normalize_optional_model_setting(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None

    @model_validator(mode="after")
    def validate_model_download(self) -> "Settings":
        if bool(self.llm_hf_repo_id) != bool(self.llm_hf_filename):
            raise ValueError("LLM_HF_REPO_ID and LLM_HF_FILENAME must be set together.")
        return self

    @property
    def effective_gpu_layers(self) -> int:
        return self.llm_gpu_layers if self.llm_device == "gpu" else 0

    @property
    def downloads_base_model(self) -> bool:
        """Whether the base model comes from Hugging Face.

        Fine-tuned mode always loads FINETUNED_MODEL_PATH (FR-04): otherwise the download
        configured for the base model would silently replace the fine-tuned one.
        """
        return self.use_rag and bool(self.llm_hf_repo_id and self.llm_hf_filename)

    @field_validator("message_buffer_seconds", "request_timeout_seconds")
    @classmethod
    def positive_duration(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Duration must be greater than zero.")
        return value

    @field_validator("port")
    @classmethod
    def valid_port(cls, value: int) -> int:
        if not 1 <= value <= 65535:
            raise ValueError("Port must be between 1 and 65535.")
        return value

    @field_validator("embedding_dimensions")
    @classmethod
    def valid_embedding_dimensions(cls, value: int) -> int:
        if value < 1:
            raise ValueError("Embedding dimensions must be positive.")
        return value

    def validate_for_service(self) -> None:
        """Raise an actionable error when a service mode lacks required settings."""
        model_path = self.base_model_path if self.use_rag else self.finetuned_model_path
        if not self.downloads_base_model and (model_path is None or not model_path.is_file()):
            mode = "base" if self.use_rag else "fine-tuned"
            raise ValueError(f"The configured {mode} model file does not exist: {model_path}")
        if (
            not self.test_mode
            and (
                not self.twilio_account_sid
                or not self.twilio_auth_token
                or not self.twilio_whatsapp_from
            )
        ):
            raise ValueError("Twilio account SID, auth token, and WhatsApp sender are required.")
        if self.embedding_model_path is None or not self.embedding_model_path.is_file():
            raise ValueError("A local embedding model file is required for hotel-document search.")
        if not self.official_source_path.is_file():
            raise ValueError(
                f"The official hotel document does not exist: {self.official_source_path}"
            )
        if not self.front_desk_contact:
            raise ValueError("FRONT_DESK_CONTACT is required for safe fallback responses.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return one settings instance so startup configuration is read once."""
    return Settings()

