from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field

from visfor.schemas.extraction import ExtractionLayerResult
from visfor.schemas.forensics import ForensicsLayerResult
from visfor.schemas.statistical import StatisticalLayerResult


class Verdict(str, Enum):
    AUTHENTIC = "AUTHENTIC"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    SUSPICIOUS = "SUSPICIOUS"
    LIKELY_FRAUDULENT = "LIKELY_FRAUDULENT"


def score_to_verdict(score: float) -> Verdict:
    if score <= 30:
        return Verdict.AUTHENTIC
    if score <= 60:
        return Verdict.NEEDS_REVIEW
    if score <= 80:
        return Verdict.SUSPICIOUS
    return Verdict.LIKELY_FRAUDULENT


class LayerResults(BaseModel):
    forensics: ForensicsLayerResult
    extraction: ExtractionLayerResult
    statistical: StatisticalLayerResult


class AnalysisResponse(BaseModel):
    analysis_id: str
    filename: str
    document_type: str
    created_at: datetime
    fraud_score: float = Field(ge=0.0, le=100.0)
    verdict: Verdict
    layers: LayerResults
    processing_time_ms: int
    pdf_page_analyzed: int | None = None


class AnalysisListItem(BaseModel):
    analysis_id: str
    filename: str
    document_type: str
    fraud_score: float
    verdict: Verdict
    created_at: datetime


class AnalysisListResponse(BaseModel):
    items: list[AnalysisListItem]
    total: int
    limit: int
    offset: int
