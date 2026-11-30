from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api.demo import install
from tests.demo.helpers import FakeExecutor, fresh_app, make_settings

FRONT = "https://ml.harshgiri.site"


@pytest.fixture
def client(demo_env: Path, tmp_path: Path) -> TestClient:
    app = fresh_app()
    install(app, make_settings(tmp_path, read_per_min=2), FakeExecutor())
    return TestClient(app, base_url="https://testserver")


def test_reads_report_the_allowance_and_a_denial_says_when_to_retry(client: TestClient) -> None:
    first = client.get("/demo/api/info", headers={"Origin": FRONT})
    assert first.headers["x-ratelimit-limit"] == "2"
    assert first.headers["x-ratelimit-remaining"] == "1"
    assert "X-RateLimit-Remaining" in first.headers["access-control-expose-headers"]
    assert client.get("/demo/api/info").headers["x-ratelimit-remaining"] == "0"
    denied = client.get("/demo/api/info")
    assert denied.status_code == 429 and 1 <= int(denied.headers["retry-after"]) <= 31


def test_other_routes_carry_no_allowance_headers(client: TestClient) -> None:
    assert "x-ratelimit-limit" not in client.get("/health").headers
