import re
from visfor.extraction.normalizer import extract_amounts_from_text, parse_idr_amount
from visfor.schemas.extraction import ExtractedDocument, LineItem, ReceiptData

# Keywords for financial summary rows (Indonesian + English)
_SUBTOTAL_RE = re.compile(r"(?:sub\s*total|dpp|harga\s*(?:netto|net)|before\s*tax)", re.I)
_TAX_RE = re.compile(r"(?:ppn|pajak|tax|vat|gst)", re.I)
_TOTAL_RE = re.compile(r"(?:total|jumlah|grand\s*total|amount\s*due|tagihan)", re.I)

# Line item: any line with a quantity * price or just a price
_LINE_ITEM_RE = re.compile(
    r"(.+?)\s+"               # description
    r"(\d+(?:[.,]\d+)?)\s*[xX@]\s*"  # qty x
    r"([\d.,]+(?:\.\d{2})?)",  # unit price
    re.I,
)


class ReceiptParser:
    def parse(self, doc: ExtractedDocument, raw_text: str | None = None) -> ReceiptData:
        text = raw_text or doc.raw_text
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        subtotal: float | None = None
        tax: float | None = None
        total: float | None = None
        line_items: list[LineItem] = []

        for line in lines:
            amounts = extract_amounts_from_text(line)
            amount = amounts[-1] if amounts else None

            if _SUBTOTAL_RE.search(line) and amount is not None:
                subtotal = amount
            elif _TAX_RE.search(line) and amount is not None:
                tax = amount
            elif _TOTAL_RE.search(line) and amount is not None:
                # Prefer the largest total-labeled amount
                if total is None or amount > total:
                    total = amount

            # Line item detection
            m = _LINE_ITEM_RE.search(line)
            if m:
                desc = m.group(1).strip()
                try:
                    qty = float(m.group(2).replace(",", "."))
                    unit_price = parse_idr_amount(m.group(3))
                    sub = qty * (unit_price or 0)
                    line_items.append(LineItem(
                        description=desc,
                        qty=qty,
                        unit_price=unit_price,
                        subtotal=sub if sub > 0 else None,
                    ))
                except (ValueError, TypeError):
                    pass

        # If no explicit subtotal but we have total + tax, derive subtotal
        if subtotal is None and total is not None and tax is not None:
            subtotal = total - tax

        # If subtotal still None but line items exist, sum them
        if subtotal is None and line_items:
            computed = sum(it.subtotal or 0 for it in line_items)
            if computed > 0:
                subtotal = computed

        return ReceiptData(
            vendor_name=doc.vendor_name,
            date=doc.date,
            npwp=doc.npwp,
            line_items=line_items,
            subtotal=subtotal,
            tax=tax,
            total=total,
            currency="IDR",
            ocr_confidence=doc.ocr_confidence,
        )
