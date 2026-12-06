"""
src/core/config.py
Pydantic-settings configuration management for MULE-X.
"""
from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator


ROOT_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """MULE-X Application Configuration."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Environment & Server
    app_name: str = "MULE-X Intelligence Workbench"
    app_version: str = "3.0.0"
    environment: str = Field(default="development", description="development, staging, production")
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    api_prefix: str = "/api/v1"

    # Data Paths
    data_dir: Path = ROOT_DIR / "data"
    serving_dir: Path = ROOT_DIR / "data" / "serving"
    evaluation_dir: Path = ROOT_DIR / "data" / "evaluation"
    models_dir: Path = ROOT_DIR / "models"
    output_dir: Path = ROOT_DIR / "output"
    config_dir: Path = ROOT_DIR / "configs"
    graph_dir: Path = ROOT_DIR / "data" / "graph_v1"
    evaluation_v2_dir: Path = ROOT_DIR / "output" / "evaluation_v2"
    sensitivity_v2_dir: Path = ROOT_DIR / "output" / "sensitivity_v2"
    temporal_oof_dir: Path = ROOT_DIR / "output" / "temporal_transformer_oof_v1"

    # Persistent Storage (PostgreSQL primary, SQLite WAL local fallback in development)
    database_url: Optional[str] = Field(
        default=None,
        description="SQLAlchemy database URL. Uses local SQLite WAL fallback when unset in non-production."
    )

    # Risk Policy & Model Metadata
    model_version: str = "v7_GBDT_Ensemble"
    risk_policy_file: str = "risk_policy.yaml"
    prioritization_policy_file: str = "prioritization_policy_v1.yaml"

    # Authentication, RBAC & Rate Limiting
    jwt_secret_key: str = Field(
        default="mulex-local-dev-secret-change-in-production-32b",
        description="HS256 signing secret. Must be overridden in production."
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    auth_enforce_read_endpoints: Optional[bool] = Field(
        default=None,
        description="When True, GET analytical endpoints require JWT. Defaults to False in development/test and True in production."
    )
    bootstrap_dev_users: bool = Field(
        default=True,
        description="Seed local demo accounts automatically in non-production if users table is empty."
    )
    rate_limit_enabled: bool = True
    rate_limit_heavy_per_minute: str = "60/minute"

    # Privacy, Security & CORS (Note: CORS enforces browser origin policy only; it is NOT authentication.)
    mask_pii: bool = True
    cors_allowed_origins: List[str] = Field(
        default=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
        ],
        description="Explicit allowed browser origins. Never combine wildcard '*' with credentials."
    )
    cors_allow_credentials: bool = Field(
        default=False,
        description="Enable credentials only when origins are explicitly restricted (never with '*')."
    )

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    def effective_cors_config(self) -> tuple[List[str], bool]:
        """Guarantee wildcard '*' is never paired with allow_credentials=True."""
        origins = [o.strip() for o in self.cors_allowed_origins if o and o.strip()]
        has_wildcard = "*" in origins
        allow_creds = bool(self.cors_allow_credentials) and not has_wildcard
        return origins, allow_creds

    def effective_database_url(self) -> str:
        """Return configured DB URL or SQLite WAL local database path."""
        if self.database_url and self.database_url.strip():
            return self.database_url.strip()
        if self.environment == "production":
            raise RuntimeError("DATABASE_URL must be explicitly set when ENVIRONMENT=production.")
        db_dir = self.data_dir / "db"
        db_dir.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{(db_dir / 'mulex.db').as_posix()}"

    def should_enforce_read_auth(self) -> bool:
        """Determine whether GET endpoints enforce JWT authentication."""
        if self.auth_enforce_read_endpoints is not None:
            return bool(self.auth_enforce_read_endpoints)
        return self.environment == "production"

    def validate_production_security(self) -> None:
        """Fail closed if production starts with unsafe default signing secrets."""
        if self.environment == "production":
            if "local-dev-secret" in self.jwt_secret_key or len(self.jwt_secret_key) < 32:
                raise RuntimeError("Unsafe or missing JWT_SECRET_KEY for production environment.")

    # Performance & Query Limits
    default_page_size: int = 25
    max_page_size: int = 100
    max_transactions_limit: int = 1000
    max_graph_nodes: int = 50
    max_graph_edges: int = 100
    max_graph_v3_nodes: int = 150
    max_graph_v3_edges: int = 600

    @property
    def risk_policy_path(self) -> Path:
        return self.config_dir / self.risk_policy_file

    @property
    def prioritization_policy_path(self) -> Path:
        return self.config_dir / self.prioritization_policy_file


settings = Settings()
