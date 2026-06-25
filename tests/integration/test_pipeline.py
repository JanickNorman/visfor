import io
import pytest
from PIL import Image, ImageDraw

from visfor.pipeline.orchestrator import AnalysisPipeline
from tests.conftest import make_solid_jpeg, make_patched_jpeg


@pytest.fixture
def pipeline(mock_registry):
    return AnalysisPipeline(mock_registry)


async def test_pipeline_returns_response(pipeline, authentic_jpeg):
    result = await pipeline.run(
        image_bytes=authentic_jpeg,
        content_type="image/jpeg",
        filename="authentic.jpg",
        document_type="receipt",
    )
    assert result.analysis_id
    assert 0.0 <= result.fraud_score <= 100.0
    assert result.verdict is not None
    assert result.layers.forensics is not None
    assert result.layers.extraction is not None
    assert result.layers.statistical is not None
    assert result.processing_time_ms > 0


async def test_pipeline_tampered_scores_higher(pipeline):
    auth = await pipeline.run(make_solid_jpeg(), "image/jpeg", "auth.jpg")
    tampered = await pipeline.run(make_patched_jpeg(), "image/jpeg", "tampered.jpg")
    # Tampered should score >= authentic (ELA layer should detect the patch)
    assert tampered.layers.forensics.score >= auth.layers.forensics.score


async def test_pipeline_unsupported_type_raises(pipeline):
    from visfor.utils.errors import UnsupportedFileTypeError
    with pytest.raises(UnsupportedFileTypeError):
        await pipeline.run(b"fake", "application/zip", "bad.zip")
