from fastapi import APIRouter

from visfor.api.v1 import analysis, health

router = APIRouter(prefix="/api/v1")
router.include_router(analysis.router)
router.include_router(health.router)
