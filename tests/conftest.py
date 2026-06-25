import io
import pytest
import numpy as np
from PIL import Image, ImageDraw

from visfor.schemas.forensics import ModelStatus


class MockResNetAdapter:
    def __init__(self, prob: float = 0.1):
        self._prob = prob
        self.status = ModelStatus.FALLBACK

    def predict_splice_probability(self, residual):
        return self._prob

    def is_operational(self):
        return True


class MockIsolationAdapter:
    def __init__(self, score: float = 0.1):
        self._score = score
        self.status = ModelStatus.FALLBACK

    def score_features(self, features):
        return self._score

    def is_operational(self):
        return True


class MockOCREngine:
    """Returns empty text blocks — no model download, no disk I/O."""
    is_available = True

    def extract_text(self, image):
        return []


class MockRegistry:
    def __init__(self, resnet_prob=0.1, isolation_score=0.1):
        self._resnet = MockResNetAdapter(resnet_prob)
        self._isolation = MockIsolationAdapter(isolation_score)
        self._ocr = MockOCREngine()

    def get_resnet(self):
        return self._resnet

    def get_isolation_forest(self):
        return self._isolation

    def get_ocr(self):
        return self._ocr

    def initialize(self):
        pass

    def health(self):
        return {"resnet50": "FALLBACK", "isolation_forest": "FALLBACK"}


def make_solid_jpeg(width=200, height=200, color=(200, 180, 160)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def make_patched_jpeg(width=200, height=200) -> bytes:
    """Create an image with a visibly different pasted region (simulates tampering)."""
    img = Image.new("RGB", (width, height), color=(200, 180, 160))
    # Paste a high-contrast block in the middle
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 80, 120, 120], fill=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.fixture
def authentic_jpeg():
    return make_solid_jpeg()


@pytest.fixture
def tampered_jpeg():
    return make_patched_jpeg()


@pytest.fixture
def mock_registry():
    return MockRegistry()
