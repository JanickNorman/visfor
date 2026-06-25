import time
import uuid
from datetime import datetime, timezone

import numpy as np

from visfor.extraction.fields import FieldExtractor
from visfor.extraction.receipt import ReceiptParser
from visfor.forensics.copy_move import CopyMoveDetector
from visfor.forensics.ela import ErrorLevelAnalyzer
from visfor.forensics.exif import EXIFAnalyzer
from visfor.forensics.noise import SensorNoiseAnalyzer
from visfor.forensics.scorer import ForensicsScorer
from visfor.ml_registry.registry import ModelRegistry
from visfor.schemas.analysis import (
    AnalysisResponse,
    LayerResults,
    Verdict,
    score_to_verdict,
)
from visfor.schemas.extraction import ExtractionLayerResult, ReceiptData
from visfor.statistical.anomaly import IsolationForestDetector
from visfor.statistical.math_validator import MathValidator
from visfor.statistical.rules import RuleEngine
from visfor.statistical.scorer import StatisticalScorer
from visfor.utils.image import load_image, resize_safe, to_numpy
from visfor.utils.logging import get_logger

logger = get_logger(__name__)


class AnalysisPipeline:
    def __init__(self, registry: ModelRegistry):
        self._registry = registry
        self._ela = ErrorLevelAnalyzer()
        self._noise = SensorNoiseAnalyzer(registry)
        self._copy_move = CopyMoveDetector()
        self._exif = EXIFAnalyzer()
        self._forensics_scorer = ForensicsScorer()
        self._ocr = registry.get_ocr()
        self._field_extractor = FieldExtractor()
        self._receipt_parser = ReceiptParser()
        self._math_validator = MathValidator()
        self._rule_engine = RuleEngine()
        self._anomaly_detector = IsolationForestDetector(registry)
        self._statistical_scorer = StatisticalScorer()

    async def run(
        self,
        image_bytes: bytes,
        content_type: str,
        filename: str,
        document_type: str = "receipt",
        language: str = "auto",
    ) -> AnalysisResponse:
        start = time.monotonic()
        analysis_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc)
        pdf_page = 1 if content_type == "application/pdf" else None

        # Load and resize image
        image = load_image(image_bytes, content_type)
        image = resize_safe(image)
        image_np = to_numpy(image)

        # ── LAYER 1: Visual Forensics ─────────────────────────────────────────
        logger.info("Layer 1: Visual Forensics", analysis_id=analysis_id)
        ela_result = self._ela.analyze(image)
        noise_result = self._noise.analyze(image)
        copy_move_result = self._copy_move.detect(image)
        exif_result = self._exif.analyze(image_bytes)
        forensics_result = self._forensics_scorer.score(
            ela_result, noise_result, copy_move_result, exif_result
        )

        # ── LAYER 2: Data Extraction ──────────────────────────────────────────
        logger.info("Layer 2: Data Extraction", analysis_id=analysis_id)
        text_blocks = self._ocr.extract_text(image_np)
        extracted_doc = self._field_extractor.extract(text_blocks)

        if document_type == "receipt":
            receipt_data = self._receipt_parser.parse(extracted_doc)
        else:
            # For non-receipt types, build a minimal ReceiptData for statistical layer
            receipt_data = ReceiptData(
                vendor_name=extracted_doc.vendor_name,
                date=extracted_doc.date,
                npwp=extracted_doc.npwp,
                ocr_confidence=extracted_doc.ocr_confidence,
            )

        extraction_result = ExtractionLayerResult(
            confidence=extracted_doc.ocr_confidence,
            vendor_name=receipt_data.vendor_name,
            date=receipt_data.date,
            npwp=receipt_data.npwp,
            subtotal=receipt_data.subtotal,
            tax=receipt_data.tax,
            total=receipt_data.total,
            line_items=receipt_data.line_items,
            currency=receipt_data.currency,
            extraction_skipped=not self._ocr.is_available,
        )

        # ── LAYER 3: Statistical ML ───────────────────────────────────────────
        logger.info("Layer 3: Statistical ML", analysis_id=analysis_id)
        validation = self._math_validator.validate(receipt_data)
        rules = self._rule_engine.check(receipt_data)
        anomaly = self._anomaly_detector.score(receipt_data)
        statistical_result = self._statistical_scorer.score(validation, rules, anomaly)

        # ── Unified Score ─────────────────────────────────────────────────────
        extraction_penalty = (1.0 - extracted_doc.ocr_confidence) * 50.0 if text_blocks else 0.0

        fraud_score = min(
            100.0,
            0.45 * forensics_result.score
            + 0.10 * extraction_penalty
            + 0.45 * statistical_result.score,
        )
        fraud_score = round(fraud_score, 2)
        verdict: Verdict = score_to_verdict(fraud_score)

        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "Analysis complete",
            analysis_id=analysis_id,
            fraud_score=fraud_score,
            verdict=verdict,
            elapsed_ms=elapsed_ms,
        )

        return AnalysisResponse(
            analysis_id=analysis_id,
            filename=filename,
            document_type=document_type,
            created_at=created_at,
            fraud_score=fraud_score,
            verdict=verdict,
            layers=LayerResults(
                forensics=forensics_result,
                extraction=extraction_result,
                statistical=statistical_result,
            ),
            processing_time_ms=elapsed_ms,
            pdf_page_analyzed=pdf_page,
        )
