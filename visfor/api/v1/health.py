from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from visfor.api.deps import get_registry, get_session

router = APIRouter()


@router.get("/health")
async def health(db: AsyncSession = Depends(get_session), registry=Depends(get_registry)):
    db_ok = False
    try:
        await db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        pass

    return {
        "status": "ok" if db_ok else "degraded",
        "models": registry.health(),
        "database": "ok" if db_ok else "error",
    }


@router.get("/models/status")
async def models_status(registry=Depends(get_registry)):
    return registry.health()
