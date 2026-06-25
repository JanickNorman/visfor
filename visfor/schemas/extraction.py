import re
from pydantic import BaseModel, Field, field_validator


def _parse_idr(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value)
    s = re.sub(r"[Rp\s]", "", s, flags=re.IGNORECASE)
    s = s.replace("IDR", "").replace(".", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


class LineItem(BaseModel):
    description: str
    qty: float | None = None
    unit_price: float | None = None
    subtotal: float | None = None

    @field_validator("unit_price", "subtotal", mode="before")
    @classmethod
    def coerce_amount(cls, v: object) -> float | None:
        return _parse_idr(v)


class ExtractedDocument(BaseModel):
    raw_text: str = ""
    vendor_name: str | None = None
    date: str | None = None
    npwp: str | None = None
    amounts_found: list[float] = []
    ocr_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ReceiptData(BaseModel):
    vendor_name: str | None = None
    date: str | None = None
    npwp: str | None = None
    line_items: list[LineItem] = []
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    currency: str = "IDR"
    ocr_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("subtotal", "tax", "total", mode="before")
    @classmethod
    def coerce_amount(cls, v: object) -> float | None:
        return _parse_idr(v)


class ExtractionLayerResult(BaseModel):
    confidence: float = Field(ge=0.0, le=1.0)
    vendor_name: str | None = None
    date: str | None = None
    npwp: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    line_items: list[LineItem] = []
    currency: str = "IDR"
    extraction_skipped: bool = False
