from pydantic import BaseModel, Field
from visfor.schemas.forensics import ModelStatus


class CheckResult(BaseModel):
    passed: bool
    expected: float | None = None
    actual: float | None = None
    note: str | None = None


class ValidationResult(BaseModel):
    line_items_sum_check: CheckResult
    tax_check: CheckResult
    total_check: CheckResult
    all_pass: bool
    checks_skipped: bool = False


class RuleViolation(BaseModel):
    rule: str
    detail: str


class RuleResult(BaseModel):
    violations: list[RuleViolation] = []
    all_pass: bool = True


class AnomalyResult(BaseModel):
    anomaly_score: float = Field(ge=0.0, le=1.0)
    model_status: ModelStatus
    flagged_features: list[str] = []
    feature_values: dict[str, float] = {}


class StatisticalLayerResult(BaseModel):
    score: float = Field(ge=0.0, le=100.0)
    math_validation: ValidationResult
    rule_engine: RuleResult
    anomaly_detection: AnomalyResult
