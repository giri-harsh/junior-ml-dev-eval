"""Public demo mode.

    from apps.api.demo import install
    install(app)   # strict no-op unless DEMO_MODE=1

When DEMO_MODE=1 the app is locked down in code (see `guard`): no uploads, no deploy, no sandbox
or code execution, scripted planner only, per-run wall clock and FLAML ceilings, one run at a
time, per-IP and global rate limits, a capped run history, and admin-only admin endpoints.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from apps.api.demo.avatar import avatar_html
from apps.api.demo.config import DemoSettings, demo_enabled
from apps.api.demo.figure import figure_html
from apps.api.demo.guard import GuardMiddleware, strip_routes
from apps.api.demo.narration import page_data
from apps.api.demo.routes import landing_response
from apps.api.demo.routes import router as demo_router
from apps.api.demo.service import DemoService, Executor, subprocess_executor

__all__ = ["DemoService", "DemoSettings", "demo_enabled", "install"]

WEB = Path(__file__).resolve().parents[2] / "web" / "demo"
ASSETS = WEB / "assets"
# Settings that could open a door the demo keeps shut; removed from the process environment.
_UNSAFE_ENV = ("JMD_SANDBOX", "QUEUE_BACKEND", "OBJECT_STORE", "JMD_WORKER", "E2B_API_KEY")


def _configure_admin() -> None:
    """DEMO_ADMIN_PASSWORD (a Space secret) becomes the single admin's argon2 hash."""
    pw = os.environ.pop("DEMO_ADMIN_PASSWORD", "")
    if pw and not os.environ.get("ADMIN_PASSWORD_HASH"):
        from harness.security.auth import hash_password

        os.environ["ADMIN_PASSWORD_HASH"] = hash_password(pw)
    os.environ.setdefault("ADMIN_USER", "admin")
    os.environ.setdefault("COOKIE_SECURE", "1")


def cors_origins() -> list[str]:
    """Origins of the static frontend (DEMO_CORS_ORIGINS, comma-separated). No credentials."""
    raw = os.environ.get("DEMO_CORS_ORIGINS", "https://ml.harshgiri.site")
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


def run_shell() -> str:
    """The live-run page: one static shell for every run id (served here and by the frontend)."""
    shell = WEB / "run.template.html"
    if not shell.is_file():
        return "<!doctype html><title>run</title><p>Run page not built.</p>"
    return (
        shell.read_text(encoding="utf-8")
        .replace("{{AVATAR}}", avatar_html())
        .replace("{{FIGURE}}", figure_html(mini=True))
        .replace("{{NARRATION_JSON}}", page_data())
    )


def install(
    app: FastAPI, settings: DemoSettings | None = None, executor: Executor | None = None
) -> DemoService | None:
    if not demo_enabled():
        return None
    if getattr(app.state, "demo_service", None) is not None:
        return app.state.demo_service  # type: ignore[no-any-return]
    for name in _UNSAFE_ENV:
        os.environ.pop(name, None)
    _configure_admin()
    s = settings or DemoSettings.from_env()
    chosen = executor
    if chosen is None and os.name == "posix" and os.environ.get("DEMO_ZYGOTE") == "1":
        from apps.api.demo.zygote_exec import ZygoteExecutor

        chosen = ZygoteExecutor()  # warm fork server: heavy imports once, not once per run
    service = DemoService(s, chosen or subprocess_executor)
    app.state.demo_service = service
    app.state.demo_ready = getattr(chosen, "ready", lambda: True)  # cold subprocess runs: always
    app.state.demo_removed_routes = strip_routes(app)
    app.state.demo_run_page = run_shell()
    app.include_router(demo_router)

    @app.get("/", include_in_schema=False)
    def landing() -> Any:
        return landing_response(s.site_dir)

    if ASSETS.is_dir():
        app.mount("/demo-assets", StaticFiles(directory=ASSETS), name="demo-assets")
    app.add_middleware(
        GuardMiddleware,  # type: ignore[arg-type]
        settings=s,
        read_limiter=service.read_limiter,
    )
    # Added after the guard, so it is outermost: preflights end here and guard denials carry CORS.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After", "X-RateLimit-Limit", "X-RateLimit-Remaining"],
    )

    inner = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(a: FastAPI) -> AsyncIterator[Any]:
        service.start()
        warm = getattr(chosen, "warm", None)
        if warm is not None:
            warm()
        try:
            async with inner(a) as state:
                yield state
        finally:
            service.stop()
            close = getattr(chosen, "close", None)
            if close is not None:
                close()

    app.router.lifespan_context = lifespan
    return service
