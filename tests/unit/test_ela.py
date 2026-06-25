import io
import pytest
from PIL import Image, ImageDraw

from visfor.forensics.ela import ErrorLevelAnalyzer


def solid_pil(color=(180, 170, 160)):
    img = Image.new("RGB", (200, 200), color=color)
    return img


def patched_pil():
    img = Image.new("RGB", (200, 200), color=(180, 170, 160))
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 80, 120, 120], fill=(255, 0, 0))
    return img


def test_ela_authentic_low_score():
    ela = ErrorLevelAnalyzer(quality=75, amplify=10)
    result = ela.analyze(solid_pil())
    assert 0.0 <= result.tamper_probability <= 1.0
    assert result.score >= 0.0


def test_ela_tampered_higher_score():
    ela = ErrorLevelAnalyzer(quality=75, amplify=10)
    authentic_result = ela.analyze(solid_pil())
    tampered_result = ela.analyze(patched_pil())
    # Tampered image should produce a different (typically higher) ELA signal
    assert tampered_result.score >= authentic_result.score


def test_ela_result_fields():
    ela = ErrorLevelAnalyzer()
    result = ela.analyze(solid_pil())
    assert hasattr(result, "tamper_probability")
    assert hasattr(result, "high_variance_regions")
    assert hasattr(result, "mean_difference")
    assert hasattr(result, "score")
    assert 0.0 <= result.score <= 100.0
