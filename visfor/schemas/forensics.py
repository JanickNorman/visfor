from enum import Enum
from pydantic import BaseModel, Field


class ModelStatus(str, Enum):
    LOADED = "LOADED"
    FALLBACK = "FALLBACK"
    UNAVAILABLE = "UNAVAILABLE"


class ELAResult(BaseModel):
    tamper_probability: float = Field(ge=0.0, le=1.0)
    high_variance_regions: int
    mean_difference: float
    score: float = Field(ge=0.0, le=100.0)


class NoiseResult(BaseModel):
    splice_probability: float = Field(ge=0.0, le=1.0)
    model_status: ModelStatus
    score: float = Field(ge=0.0, le=100.0)


class MatchedRegion(BaseModel):
    source_box: list[int]
    target_box: list[int]


class CopyMoveResult(BaseModel):
    clone_probability: float = Field(ge=0.0, le=1.0)
    matched_region_pairs: int
    matched_regions: list[MatchedRegion] = []
    score: float = Field(ge=0.0, le=100.0)


class EXIFResult(BaseModel):
    editing_software_detected: bool
    software_found: str | None = None
    date_inconsistency: bool
    missing_expected_tags: list[str] = []
    has_exif: bool
    integrity_score: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=0.0, le=100.0)


class ForensicsLayerResult(BaseModel):
    score: float = Field(ge=0.0, le=100.0)
    ela: ELAResult
    sensor_noise: NoiseResult
    copy_move: CopyMoveResult
    exif: EXIFResult
