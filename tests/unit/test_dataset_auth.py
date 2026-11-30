"""Dataset upload and every dataset read need the admin session."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.routes import datasets
from apps.api.store import LocalObjectStore
from harness.security import auth

CSV = {"file": ("d.csv", b"a,b\n1,2\n3,4\n")}


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("JWT_SECRET", "jwt-secret-for-dataset-auth-tests")
    root = tmp_path / "store"
    datasets.set_store(LocalObjectStore(root))
    yield root
    datasets.set_store(None)


@pytest.mark.parametrize("cookie", [None, "not-a-jwt"])
def test_upload_without_a_session_is_refused_and_stores_nothing(
    store: Path, cookie: str | None
) -> None:
    client = TestClient(app)
    if cookie:
        client.cookies.set(auth.COOKIE, cookie)
    assert client.post("/v1/datasets", files=CSV).status_code == 401
    assert [p for p in store.rglob("*") if p.is_file()] == []


@pytest.mark.parametrize("view", ["status", "profile", "quality"])
def test_an_uploaded_dataset_is_only_readable_with_a_session(store: Path, view: str) -> None:
    admin = TestClient(app)
    admin.cookies.set(auth.COOKIE, auth.issue_token("root"))
    up = admin.post("/v1/datasets", files=CSV)
    assert up.status_code == 202
    url = f"/v1/datasets/{up.json()['dataset_id']}/{view}"
    assert TestClient(app).get(url).status_code == 401
    assert admin.get(url).status_code == 200
