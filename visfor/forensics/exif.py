import io
from datetime import datetime
from typing import Any

from visfor.schemas.forensics import EXIFResult
from visfor.utils.logging import get_logger

logger = get_logger(__name__)

EDITING_SOFTWARE_SIGNATURES = [
    "adobe photoshop",
    "gimp",
    "canva",
    "paint.net",
    "lightroom",
    "affinity photo",
    "snapseed",
    "pixlr",
    "fotor",
    "inkscape",
    "corel",
]

EXPECTED_PHONE_TAGS = ["Image Make", "Image Model", "EXIF DateTimeOriginal"]
DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"


class EXIFAnalyzer:
    def analyze(self, image_bytes: bytes) -> EXIFResult:
        try:
            import exifread
            tags = exifread.process_file(io.BytesIO(image_bytes), details=False)
        except Exception as exc:
            logger.warning("EXIF read failed", error=str(exc))
            tags = {}

        has_exif = bool(tags)
        software_found: str | None = None
        editing_detected = False
        date_inconsistency = False
        missing_tags: list[str] = []

        # Software signature check
        software_tag = tags.get("Image Software")
        if software_tag:
            software_str = str(software_tag).strip()
            for sig in EDITING_SOFTWARE_SIGNATURES:
                if sig in software_str.lower():
                    editing_detected = True
                    software_found = software_str
                    break

        # Date consistency check
        dt_original = _parse_exif_date(tags.get("EXIF DateTimeOriginal"))
        dt_modified = _parse_exif_date(tags.get("Image DateTime"))
        if dt_original and dt_modified:
            delta = abs((dt_modified - dt_original).total_seconds())
            if delta > 60:  # more than 1 minute gap between original capture and recorded date
                date_inconsistency = True

        # Missing expected tags for phone photos
        for tag in EXPECTED_PHONE_TAGS:
            if tag not in tags:
                missing_tags.append(tag)

        # Compute integrity score: 1.0 = clean, 0.0 = many red flags
        red_flags = 0
        if editing_detected:
            red_flags += 3
        if date_inconsistency:
            red_flags += 2
        if not has_exif:
            red_flags += 1
        if len(missing_tags) >= 2:
            red_flags += 1

        integrity_score = max(0.0, 1.0 - red_flags / 7.0)
        score = (1.0 - integrity_score) * 100.0

        return EXIFResult(
            editing_software_detected=editing_detected,
            software_found=software_found,
            date_inconsistency=date_inconsistency,
            missing_expected_tags=missing_tags,
            has_exif=has_exif,
            integrity_score=round(integrity_score, 4),
            score=round(score, 2),
        )


def _parse_exif_date(tag: Any) -> datetime | None:
    if tag is None:
        return None
    try:
        return datetime.strptime(str(tag).strip(), DATETIME_FORMAT)
    except ValueError:
        return None
