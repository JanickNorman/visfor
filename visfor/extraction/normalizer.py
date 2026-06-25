import re
from dateutil import parser as dateutil_parser

# Matches Indonesian currency: Rp 1.500.000 / IDR1500000 / 1,500,000.00
_IDR_PATTERN = re.compile(
    r"(?:Rp\.?\s*|IDR\s*)"  # optional prefix
    r"([\d]{1,3}(?:[.,\s][\d]{3})*(?:[.,][\d]{1,2})?)",
    re.IGNORECASE,
)

# Standalone number that looks like money (> 3 digits, reasonable range)
_STANDALONE_AMOUNT = re.compile(r"\b(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?)\b")


def parse_idr_amount(text: str) -> float | None:
    """Convert IDR string to float. Returns None if unparseable."""
    # Remove currency symbols and whitespace
    cleaned = re.sub(r"[Rp\s]", "", text, flags=re.IGNORECASE)
    cleaned = cleaned.replace("IDR", "").strip()

    # Indonesian uses period as thousands separator, comma as decimal (or vice versa)
    # Detect format by last separator
    if "." in cleaned and "," in cleaned:
        last_dot = cleaned.rfind(".")
        last_comma = cleaned.rfind(",")
        if last_dot > last_comma:
            # 1.500,00 format — comma is decimal
            cleaned = cleaned.replace(",", "X").replace(".", "").replace("X", ".")
        else:
            # 1,500.00 format — dot is decimal
            cleaned = cleaned.replace(",", "")
    elif "." in cleaned:
        # Could be thousands separator (Rp 1.500.000) or decimal
        parts = cleaned.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[-1]) == 3):
            # thousands separator
            cleaned = cleaned.replace(".", "")
        # else it's a decimal dot — leave as is
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[-1]) <= 2:
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")

    try:
        value = float(cleaned)
        return value if 0 < value < 1e12 else None
    except ValueError:
        return None


def extract_amounts_from_text(text: str) -> list[float]:
    results: list[float] = []
    for match in _IDR_PATTERN.finditer(text):
        val = parse_idr_amount(match.group(0))
        if val is not None:
            results.append(val)

    if not results:
        for match in _STANDALONE_AMOUNT.finditer(text):
            val = parse_idr_amount(match.group(0))
            if val is not None:
                results.append(val)

    return results


def parse_date(text: str) -> str | None:
    """Try to parse a date string, return ISO format or None."""
    try:
        dt = dateutil_parser.parse(text, dayfirst=True)
        return dt.date().isoformat()
    except (ValueError, OverflowError):
        return None
