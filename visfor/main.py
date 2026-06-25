from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

from visfor.api import deps
from visfor.api.router import router
from visfor.database import init_db
from visfor.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    logger.info("visfor starting up")
    await init_db()
    registry = deps.get_registry()
    registry.initialize()
    logger.info("model registry initialized", models=registry.health())
    yield
    logger.info("visfor shutting down")


app = FastAPI(
    title="visfor — Visual Forensics",
    description="3-layer ML document fraud detection",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)

static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    async def serve_ui():
        return FileResponse(os.path.join(static_dir, "index.html"))
