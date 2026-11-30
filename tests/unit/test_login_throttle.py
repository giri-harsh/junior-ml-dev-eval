"""Failed admin logins are throttled per client address."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.routes import admin
from harness.security import auth
from harness.security.ratelimit import RateLimiter

PASSWORD = "pw-for-throttle-tests"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Clock:
    monkeypatch.setenv("ADMIN_USER", "root")
    monkeypatch.setenv("ADMIN_PASSWORD_HASH", auth.hash_password(PASSWORD))
    monkeypatch.setenv("JWT_SECRET", "jwt-secret-for-login-throttle-tests")
    monkeypatch.setenv("AUDIT_DB", f"{tmp_path}/audit.db")
    clock = Clock()
    monkeypatch.setattr(admin, "login_limiter", RateLimiter(10, 60.0, clock), raising=False)
    return clock


def _login(password: str, address: str = "203.0.113.1") -> tuple[int, str | None]:
    client = TestClient(app, client=(address, 50000))
    r = client.post("/v1/auth/login", json={"user": "root", "password": password})
    return r.status_code, r.headers.get("retry-after")


def test_repeated_wrong_passwords_are_throttled(clock: Clock) -> None:
    codes = [_login("wrong")[0] for _ in range(25)]
    assert codes == [401] * 10 + [429] * 15
    status, retry_after = _login(PASSWORD)  # guessing right while throttled does not help
    assert status == 429 and retry_after is not None and int(retry_after) >= 1


def test_the_right_password_works_again_after_the_wait(clock: Clock) -> None:
    for _ in range(11):
        _login("wrong")
    clock.t += int(_login("wrong")[1] or 0)
    assert _login(PASSWORD)[0] == 200


def test_successful_logins_do_not_use_up_the_allowance(clock: Clock) -> None:
    assert {_login(PASSWORD)[0] for _ in range(30)} == {200}
    assert [_login("wrong")[0] for _ in range(11)] == [401] * 10 + [429]


def test_one_address_cannot_throttle_another(clock: Clock) -> None:
    for _ in range(11):
        _login("wrong", "198.51.100.7")
    assert _login(PASSWORD, "203.0.113.1")[0] == 200


def test_unconfigured_login_stays_503(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADMIN_PASSWORD_HASH")
    assert {_login("x")[0] for _ in range(15)} == {503}
