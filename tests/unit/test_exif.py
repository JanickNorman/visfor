import io
import struct
from PIL import Image

from visfor.forensics.exif import EXIFAnalyzer


def jpeg_no_exif() -> bytes:
    img = Image.new("RGB", (100, 100), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_no_exif_analysis():
    analyzer = EXIFAnalyzer()
    result = analyzer.analyze(jpeg_no_exif())
    assert result.editing_software_detected is False
    assert result.has_exif is False
    assert 0.0 <= result.integrity_score <= 1.0
    assert 0.0 <= result.score <= 100.0


def test_result_fields_present():
    analyzer = EXIFAnalyzer()
    result = analyzer.analyze(jpeg_no_exif())
    assert hasattr(result, "editing_software_detected")
    assert hasattr(result, "date_inconsistency")
    assert hasattr(result, "missing_expected_tags")
    assert isinstance(result.missing_expected_tags, list)


def test_score_range():
    analyzer = EXIFAnalyzer()
    result = analyzer.analyze(jpeg_no_exif())
    assert 0.0 <= result.score <= 100.0
