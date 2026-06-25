from visfor.extraction.fields import FieldExtractor
from visfor.extraction.ocr import OCRTextBlock


def make_blocks(texts: list[str], confidence: float = 0.9) -> list[OCRTextBlock]:
    return [
        OCRTextBlock(text=t, confidence=confidence, bounding_box=[[0, i*20], [200, i*20], [200, (i+1)*20], [0, (i+1)*20]])
        for i, t in enumerate(texts)
    ]


def test_extract_amounts():
    blocks = make_blocks(["Subtotal Rp 1.500.000", "PPN Rp 165.000", "Total Rp 1.665.000"])
    doc = FieldExtractor().extract(blocks)
    assert len(doc.amounts_found) >= 2
    assert any(abs(a - 1_500_000) < 1 for a in doc.amounts_found)


def test_extract_npwp():
    blocks = make_blocks(["NPWP: 01.234.567.8-901.000"])
    doc = FieldExtractor().extract(blocks)
    assert doc.npwp == "01.234.567.8-901.000"


def test_extract_date():
    blocks = make_blocks(["Tanggal: 20/06/2026"])
    doc = FieldExtractor().extract(blocks)
    assert doc.date is not None
    assert "2026" in doc.date


def test_empty_blocks():
    doc = FieldExtractor().extract([])
    assert doc.vendor_name is None
    assert doc.amounts_found == []
    assert doc.ocr_confidence == 0.0


def test_ocr_confidence_computed():
    blocks = make_blocks(["PT. Sumber Makmur"], confidence=0.85)
    doc = FieldExtractor().extract(blocks)
    assert abs(doc.ocr_confidence - 0.85) < 0.01
