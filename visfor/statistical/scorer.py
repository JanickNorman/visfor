from visfor.schemas.statistical import (
    AnomalyResult,
    RuleResult,
    StatisticalLayerResult,
    ValidationResult,
)

MATH_WEIGHT = 0.35
RULE_WEIGHT = 0.30
ANOMALY_WEIGHT = 0.35


class StatisticalScorer:
    def score(
        self,
        validation: ValidationResult,
        rules: RuleResult,
        anomaly: AnomalyResult,
    ) -> StatisticalLayerResult:
        # Math validation: each failed check adds points
        if validation.checks_skipped:
            math_score = 0.0
        else:
            checks = [
                validation.line_items_sum_check,
                validation.tax_check,
                validation.total_check,
            ]
            failed = sum(1 for c in checks if not c.passed)
            math_score = (failed / len(checks)) * 100.0

        # Rule violations: each violation adds ~25 points, capped at 100
        rule_score = min(100.0, len(rules.violations) * 25.0)

        # Anomaly: already 0-1, convert to 0-100
        anomaly_score = anomaly.anomaly_score * 100.0

        combined = (
            math_score * MATH_WEIGHT
            + rule_score * RULE_WEIGHT
            + anomaly_score * ANOMALY_WEIGHT
        )

        return StatisticalLayerResult(
            score=round(min(100.0, combined), 2),
            math_validation=validation,
            rule_engine=rules,
            anomaly_detection=anomaly,
        )
