"""全局配置：全部从环境变量 / .env 读取，缺省值保证零配置可启动。"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # 总开关
    providers: str = Field(
        "local_whisper,dashscope,xfyun,tencent,openai_like,mock",
        validation_alias="SPEECH_PROVIDERS",
    )
    baseline: str = Field("local_whisper", validation_alias="SPEECH_BASELINE")
    language: str = Field("zh", validation_alias="SPEECH_LANGUAGE")
    provider_timeout: float = Field(60.0, validation_alias="SPEECH_PROVIDER_TIMEOUT")
    host: str = Field("127.0.0.1", validation_alias="SPEECH_HOST")
    port: int = Field(8100, validation_alias="SPEECH_PORT")
    data_dir: Path = Field(Path("data"), validation_alias="SPEECH_DATA_DIR")
    max_upload_mb: int = Field(200, validation_alias="SPEECH_MAX_UPLOAD_MB")
    max_pending_jobs: int = Field(50, validation_alias="SPEECH_MAX_PENDING_JOBS")
    public_base_url: str = Field("", validation_alias="SPEECH_PUBLIC_BASE_URL")

    # 本地 faster-whisper
    whisper_model: str = Field("small", validation_alias="WHISPER_MODEL")
    whisper_device: str = Field("cpu", validation_alias="WHISPER_DEVICE")
    whisper_compute_type: str = Field("int8", validation_alias="WHISPER_COMPUTE_TYPE")
    whisper_model_dir: str = Field("models", validation_alias="WHISPER_MODEL_DIR")
    whisper_beam_size: int = Field(5, validation_alias="WHISPER_BEAM_SIZE")

    # 阿里云百炼
    dashscope_api_key: str = Field("", validation_alias="DASHSCOPE_API_KEY")
    dashscope_base_url: str = Field(
        "https://dashscope.aliyuncs.com", validation_alias="DASHSCOPE_BASE_URL"
    )
    dashscope_asr_model: str = Field(
        "qwen3-asr-flash", validation_alias="DASHSCOPE_ASR_MODEL"
    )
    dashscope_workspace: str = Field("", validation_alias="DASHSCOPE_WORKSPACE")

    # 讯飞
    xfyun_app_id: str = Field("", validation_alias="XFYUN_APP_ID")
    xfyun_api_key: str = Field("", validation_alias="XFYUN_API_KEY")
    xfyun_api_secret: str = Field("", validation_alias="XFYUN_API_SECRET")

    # 腾讯云
    tencent_secret_id: str = Field("", validation_alias="TENCENT_SECRET_ID")
    tencent_secret_key: str = Field("", validation_alias="TENCENT_SECRET_KEY")
    tencent_region: str = Field("ap-shanghai", validation_alias="TENCENT_REGION")
    tencent_engine: str = Field("16k_zh", validation_alias="TENCENT_ENGINE")

    # OpenAI 兼容
    openai_api_key: str = Field("", validation_alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        "https://api.openai.com/v1", validation_alias="OPENAI_BASE_URL"
    )
    openai_asr_model: str = Field("whisper-1", validation_alias="OPENAI_ASR_MODEL")

    def provider_list(self) -> list[str]:
        """按配置顺序返回提供方 id 列表。"""
        return [p.strip() for p in self.providers.split(",") if p.strip()]

    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    def ensure_dirs(self) -> None:
        for d in (self.upload_dir(), self.jobs_dir(), Path(self.whisper_model_dir)):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
