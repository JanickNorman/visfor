import json
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from visfor.api.deps import get_registry, get_session
from visfor.models.analysis import AnalysisRecord, LayerResultRecord
from visfor.schemas.analysis import (
    AnalysisListItem,
    AnalysisListResponse,
    AnalysisResponse,
    Verdict,
)
from visfor.utils.errors import AnalysisNotFoundError

router = APIRouter()

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "application/pdf"}


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(
    file: UploadFile = File(...),
    document_type: str = Form(default="receipt"),
    language: str = Form(default="auto"),
    db: AsyncSession = Depends(get_session),
    registry=Depends(get_registry),
):
    content_type = file.content_type or ""
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{content_type}'. Accepted: image/jpeg, image/png, application/pdf",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=422, detail="Uploaded file is empty")

    from visfor.pipeline.orchestrator import AnalysisPipeline
    pipeline = AnalysisPipeline(registry)

    result: AnalysisResponse = await pipeline.run(
        image_bytes=data,
        content_type=content_type,
        filename=file.filename or "upload",
        document_type=document_type,
        language=language,
    )

    # Persist
    record = AnalysisRecord(
        id=result.analysis_id,
        filename=result.filename,
        document_type=result.document_type,
        fraud_score=result.fraud_score,
        verdict=result.verdict.value,
        created_at=result.created_at,
        processing_ms=result.processing_time_ms,
        pdf_page_analyzed=result.pdf_page_analyzed,
    )
    db.add(record)

    for layer_name, layer_obj in [
        ("forensics", result.layers.forensics),
        ("extraction", result.layers.extraction),
        ("statistical", result.layers.statistical),
    ]:
        db.add(LayerResultRecord(
            id=str(uuid.uuid4()),
            analysis_id=result.analysis_id,
            layer_name=layer_name,
            score=layer_obj.score if hasattr(layer_obj, "score") else 0.0,
            result_json=layer_obj.model_dump_json(),
            created_at=datetime.now(timezone.utc),
        ))

    await db.commit()
    return result


@router.get("/results", response_model=AnalysisListResponse)
async def list_results(
    limit: int = 20,
    offset: int = 0,
    verdict: str | None = None,
    db: AsyncSession = Depends(get_session),
):
    query = select(AnalysisRecord).order_by(AnalysisRecord.created_at.desc())
    count_query = select(func.count()).select_from(AnalysisRecord)

    if verdict:
        query = query.where(AnalysisRecord.verdict == verdict)
        count_query = count_query.where(AnalysisRecord.verdict == verdict)

    total = (await db.execute(count_query)).scalar_one()
    rows = (await db.execute(query.limit(limit).offset(offset))).scalars().all()

    return AnalysisListResponse(
        items=[
            AnalysisListItem(
                analysis_id=r.id,
                filename=r.filename,
                document_type=r.document_type,
                fraud_score=r.fraud_score,
                verdict=Verdict(r.verdict),
                created_at=r.created_at,
            )
            for r in rows
        ],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/results/{analysis_id}", response_model=AnalysisResponse)
async def get_result(analysis_id: str, db: AsyncSession = Depends(get_session)):
    record = await db.get(AnalysisRecord, analysis_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found")

    layers_data: dict = {}
    layer_records = (
        await db.execute(
            select(LayerResultRecord).where(LayerResultRecord.analysis_id == analysis_id)
        )
    ).scalars().all()

    for lr in layer_records:
        layers_data[lr.layer_name] = json.loads(lr.result_json)

    from visfor.schemas.forensics import ForensicsLayerResult
    from visfor.schemas.extraction import ExtractionLayerResult
    from visfor.schemas.statistical import StatisticalLayerResult
    from visfor.schemas.analysis import LayerResults

    return AnalysisResponse(
        analysis_id=record.id,
        filename=record.filename,
        document_type=record.document_type,
        created_at=record.created_at,
        fraud_score=record.fraud_score,
        verdict=Verdict(record.verdict),
        layers=LayerResults(
            forensics=ForensicsLayerResult(**layers_data.get("forensics", {})),
            extraction=ExtractionLayerResult(**layers_data.get("extraction", {})),
            statistical=StatisticalLayerResult(**layers_data.get("statistical", {})),
        ),
        processing_time_ms=record.processing_ms,
        pdf_page_analyzed=record.pdf_page_analyzed,
    )


@router.delete("/results/{analysis_id}", status_code=204)
async def delete_result(analysis_id: str, db: AsyncSession = Depends(get_session)):
    record = await db.get(AnalysisRecord, analysis_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found")
    await db.delete(record)
    await db.commit()
