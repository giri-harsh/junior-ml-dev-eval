"""Static checks of the published ports and the scorer healthcheck in the compose file."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

COMPOSE = Path("deploy/compose/docker-compose.yml")


def _services() -> dict:  # type: ignore[type-arg]
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]  # type: ignore[no-any-return]


def test_every_published_port_is_remappable_and_documented() -> None:
    ports = [p for svc in _services().values() for p in svc.get("ports", [])]
    assert ports and all(re.fullmatch(r"\$\{[A-Z_]+_PORT:-(\d+)\}:\d+", p) for p in ports), ports
    example = Path(".env.example").read_text(encoding="utf-8").splitlines()
    for port in ports:
        name, default = port[2:].split("}")[0].split(":-")
        assert f"{name}={default}" in example, name


def test_scorer_has_a_healthcheck_on_its_container_port() -> None:
    svc = _services()["scorer"]
    assert "localhost:8001/healthz" in svc["healthcheck"]["test"][-1]
    assert svc["ports"][0].endswith(":8001")
    assert svc["environment"]["SCORER_DATA"] == "/scorer_data"
