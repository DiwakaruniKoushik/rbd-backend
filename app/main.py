# app/main.py

"""
Reliability Analysis Backend — FastAPI application.

Deterministic reliability / RAMS module for the SLIKWORKS platform:
RBD · MTTF · Critical Parts · Warranty · In-field Updates, driven by BOM upload.
Routers are mounted under /api/v1/reliability. Plan: ../reliability-analysis-research/RELIABILITY_MODULE_BUILD_PLAN.md
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db import connect_to_mongo, close_mongo_connection, get_database
from app.api.v1 import analyses, components, groups, rbd, solve, bom, field_update, architecture


async def ensure_indexes():
    """Create MongoDB indexes for the reliability_* collections (shared platform database)."""
    db = await get_database()
    await db.reliability_analyses.create_index("project_id")
    await db.reliability_components.create_index("analysis_id")
    await db.reliability_components.create_index("group_id")
    await db.reliability_groups.create_index("analysis_id")
    await db.reliability_rbd.create_index("analysis_id", unique=True)
    await db.reliability_life_data.create_index([("analysis_id", 1), ("component_id", 1)], unique=True)
    await db.reliability_bom_files.create_index("analysis_id")
    await db.reliability_bom_mappings.create_index(
        [("analysis_id", 1), ("source_signature.header_fingerprint", 1), ("version", -1)]
    )
    await db.reliability_results.create_index("analysis_id", unique=True)
    print("  MongoDB indexes ensured")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await connect_to_mongo()
    await ensure_indexes()
    yield
    await close_mongo_connection()


app = FastAPI(
    title="Reliability Analysis Backend API",
    description="Deterministic reliability/RAMS engine (RBD · MTTF · Critical Parts · Warranty · In-field Updates)",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PREFIX = "/api/v1/reliability"
app.include_router(analyses.router, prefix=PREFIX, tags=["analyses"])
app.include_router(components.router, prefix=PREFIX, tags=["components"])
app.include_router(groups.router, prefix=PREFIX, tags=["groups"])
app.include_router(rbd.router, prefix=PREFIX, tags=["rbd"])
app.include_router(solve.router, prefix=PREFIX, tags=["solve"])
app.include_router(bom.router, prefix=PREFIX, tags=["bom"])
app.include_router(field_update.router, prefix=PREFIX, tags=["field-update"])
app.include_router(architecture.router, prefix=PREFIX, tags=["architecture"])


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "reliability-backend"}
