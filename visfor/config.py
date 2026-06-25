from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "sqlite+aiosqlite:///./visfor.db"
    weights_dir: str = "./weights"

    # ELA parameters
    ela_quality: int = 75
    ela_amplify: int = 10

    # OCR
    ocr_languages: list[str] = ["id", "en"]

    # Indonesian tax
    ppn_rate: float = 0.11

    # IsolationForest
    isolation_n_estimators: int = 100
    isolation_contamination: float = 0.05

    # Model fallback flags
    resnet_fallback_enabled: bool = True

    # Logging
    log_level: str = "INFO"

    model_config = {"env_file": ".env"}


settings = Settings()
