import io
import pytest
from httpx import AsyncClient, ASGITransport

from visfor.main import app
from visfor.api import deps
from visfor import database
from visfor.database import Base
from tests.conftest import make_solid_jpeg, MockRegistry


@pytest.fixture(autouse=True)
async def setup_test_db(tmp_path):
    """Use a fresh per-test SQLite file so tests are isolated and don't touch the real DB."""
    db_url = f"sqlite+aiosqlite:///{tmp_path}/test.db"
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
    engine = create_async_engine(db_url, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    # Patch the app's session factory
    original_engine = database.engine
    original_factory = database.AsyncSessionLocal
    database.engine = engine
    database.AsyncSessionLocal = session_factory

    deps.set_registry(MockRegistry())
    yield
    deps.set_registry(None)
    database.engine = original_engine
    database.AsyncSessionLocal = original_factory
    await engine.dispose()


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def test_health_endpoint(client):
    resp = await client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "models" in data
    assert "database" in data


async def test_analyze_valid_jpeg(client):
    jpeg = make_solid_jpeg()
    resp = await client.post(
        "/api/v1/analyze",
        files={"file": ("receipt.jpg", io.BytesIO(jpeg), "image/jpeg")},
        data={"document_type": "receipt"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "fraud_score" in data
    assert "verdict" in data
    assert "analysis_id" in data
    assert "layers" in data


async def test_analyze_invalid_type(client):
    resp = await client.post(
        "/api/v1/analyze",
        files={"file": ("bad.txt", io.BytesIO(b"hello"), "text/plain")},
        data={"document_type": "receipt"},
    )
    assert resp.status_code == 422


async def test_get_result_not_found(client):
    resp = await client.get("/api/v1/results/nonexistent-id")
    assert resp.status_code == 404


async def test_list_results(client):
    resp = await client.get("/api/v1/results")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "total" in data


async def test_analyze_and_retrieve(client):
    jpeg = make_solid_jpeg()
    post_resp = await client.post(
        "/api/v1/analyze",
        files={"file": ("test.jpg", io.BytesIO(jpeg), "image/jpeg")},
        data={"document_type": "receipt"},
    )
    assert post_resp.status_code == 200
    analysis_id = post_resp.json()["analysis_id"]

    get_resp = await client.get(f"/api/v1/results/{analysis_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["analysis_id"] == analysis_id


async def test_delete_result(client):
    jpeg = make_solid_jpeg()
    post_resp = await client.post(
        "/api/v1/analyze",
        files={"file": ("del.jpg", io.BytesIO(jpeg), "image/jpeg")},
        data={"document_type": "receipt"},
    )
    analysis_id = post_resp.json()["analysis_id"]

    del_resp = await client.delete(f"/api/v1/results/{analysis_id}")
    assert del_resp.status_code == 204

    get_resp = await client.get(f"/api/v1/results/{analysis_id}")
    assert get_resp.status_code == 404
