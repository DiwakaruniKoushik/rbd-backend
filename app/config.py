# app/config.py

import os
from typing import List
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Reliability Analysis Backend configuration.

    Deterministic reliability/RAMS module for the SLIKWORKS platform.
    All secrets and production URLs MUST come from environment variables;
    only localhost fallbacks remain for local-dev convenience.
    """

    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "local")
    RAILWAY_ENVIRONMENT: str = os.getenv("RAILWAY_ENVIRONMENT", "")

    # MongoDB (the shared platform database — same instance as every other service)
    MONGODB_URI: str = os.getenv(
        "MONGODB_URI",
        os.getenv("MONGOURL", "mongodb://localhost:27017"),
    )
    MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE", "fmea_db_preview")

    # Supabase (all from env — no hardcoded defaults)
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "")
    SUPABASE_JWT_SECRET: str = os.getenv("SUPABASE_JWT_SECRET", "")

    # Server (launched on 5009 locally — see workspace .claude/launch.json)
    PORT: int = int(os.getenv("PORT", "5009"))
    HOST: str = os.getenv("HOST", "0.0.0.0")

    # BOM upload guardrail (deterministic module: fail closed, cap file size)
    MAX_BOM_BYTES: int = int(os.getenv("MAX_BOM_BYTES", str(10 * 1024 * 1024)))  # 10 MB

    # Cross-backend URLs (from env — only localhost fallback)
    COLLABORATION_BACKEND_URL: str = os.getenv(
        "COLLABORATION_BACKEND_URL",
        "http://127.0.0.1:5002",
    )
    COLLABORATION_WEBHOOK_SECRET: str = os.getenv("COLLABORATION_WEBHOOK_SECRET", "")

    # AI (OPTIONAL) — used ONLY for first-pass component extraction from an uploaded
    # architecture-diagram image. The numeric reliability engine stays fully
    # deterministic; the AI proposes a component list + connectivity that the user
    # reviews and confirms before anything is computed.
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    RELIABILITY_LLM_MODEL: str = os.getenv("RELIABILITY_LLM_MODEL", "claude-sonnet-4-6")

    # CORS — driven by the CORS_ORIGINS env var (comma-separated string).
    #
    # NOTE: this is intentionally a plain property, NOT a `List[str]` settings
    # field. pydantic-settings JSON-decodes any env var whose field type is a
    # list, which would crash on a comma-separated value ("Expecting value").
    # Reading os.getenv here and splitting manually keeps the simple
    # `CORS_ORIGINS=https://a.com,https://b.com` format working.
    @property
    def cors_origins(self) -> List[str]:
        origins = [
            "http://localhost:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:3001",
        ]
        custom = os.getenv("CORS_ORIGINS", "")
        if custom:
            origins.extend([o.strip() for o in custom.split(",") if o.strip()])
        return origins

    class Config:
        env_file = ".env"
        case_sensitive = True
        env_ignore_empty = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Set as a plain attribute (not a pydantic field) so pydantic-settings
        # never tries to JSON-decode the comma-separated CORS_ORIGINS env var.
        object.__setattr__(self, "CORS_ORIGINS", self.cors_origins)
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        print("  Reliability Backend Configuration:")
        print(f"   Environment: {env}")
        print(f"   Database: {self.MONGODB_DATABASE}")
        print(f"   Port: {self.PORT}")
        print(f"   Collaboration Backend: {self.COLLABORATION_BACKEND_URL}")
        self._warn_if_missing_required()

    def _warn_if_missing_required(self) -> None:
        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        if env == "local":
            return
        required = {
            "SUPABASE_URL": self.SUPABASE_URL,
            "SUPABASE_ANON_KEY": self.SUPABASE_ANON_KEY,
            "SUPABASE_JWT_SECRET": self.SUPABASE_JWT_SECRET,
        }
        missing = [k for k, v in required.items() if not v]
        if missing:
            print(f"⚠️  Reliability Backend: missing required env vars in {env}: {missing}")


settings = Settings()
