import re
from visfor.extraction.normalizer import extract_amounts_from_text, parse_date
from visfor.extraction.ocr import OCRTextBlock
from visfor.schemas.extraction import ExtractedDocument

# NPWP: XX.XXX.XXX.X-XXX.XXX
_NPWP_PATTERN = re.compile(r"\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}")
_DATE_PATTERN = re.compile(
    r"\b(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|\d{4}[/\-]\d{2}[/\-]\d{2})\b"
)

# Keywords for vendor identification
_VENDOR_KEYWORDS = re.compile(
    r"(?:PT\.?\s+|CV\.?\s+|UD\.?\s+|TOKO\s+)?([A-Z][A-Za-z\s&]{3,40})",
    re.IGNORECASE,
)


class FieldExtractor:
    def extract(self, text_blocks: list[OCRTextBlock]) -> ExtractedDocument:
        if not text_blocks:
            return ExtractedDocument()

        full_text = " ".join(b.text for b in text_blocks)
        raw_text_lines = "\n".join(b.text for b in text_blocks)

        # Confidence: mean of high-confidence blocks
        confidences = [b.confidence for b in text_blocks if b.confidence > 0]
        ocr_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        amounts = extract_amounts_from_text(full_text)
        date = _extract_date(full_text)
        npwp = _extract_npwp(full_text)
        vendor = _extract_vendor(text_blocks)

        return ExtractedDocument(
            raw_text=raw_text_lines,
            vendor_name=vendor,
            date=date,
            npwp=npwp,
            amounts_found=amounts,
            ocr_confidence=round(ocr_confidence, 4),
        )


def _extract_date(text: str) -> str | None:
    matches = _DATE_PATTERN.findall(text)
    for m in matches:
        parsed = parse_date(m)
        if parsed:
            return parsed
    return None


def _extract_npwp(text: str) -> str | None:
    m = _NPWP_PATTERN.search(text)
    return m.group(0) if m else None


def _extract_vendor(blocks: list[OCRTextBlock]) -> str | None:
    """Heuristic: vendor name is usually in the first 3 blocks with high confidence."""
    header_candidates = sorted(blocks, key=lambda b: b.bounding_box[0][1])[:5]
    for block in header_candidates:
        text = block.text.strip()
        if len(text) > 4 and block.confidence > 0.7:
            # Avoid pure numbers or very short tokens
            if not re.match(r"^\d+$", text):
                return text
    return None
