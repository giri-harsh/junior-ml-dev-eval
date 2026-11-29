"""The key loader must never read outside the repository unless told to."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from harness.gateway.envload import ALLOWED, load_llm_keys

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*ALLOWED, "JMD_ENV_FILE"):
        monkeypatch.setenv(name, "")  # setenv, not delenv, so the loader's writes are undone


def test_default_never_reads_outside_the_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[Path] = []

    def record(self: Path) -> bool:
        probed.append(self.resolve())
        return False  # note the candidate file, read nothing

    monkeypatch.chdir(tmp_path)  # run from outside the repo
    with monkeypatch.context() as m:
        m.setattr(Path, "is_file", record)
        assert load_llm_keys() == []
    assert probed == [REPO / ".env"]


def test_explicit_env_file_replaces_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = tmp_path / "keys.env"
    keys.write_text("GROQ_API_KEY=from-file\nUNRELATED=x\n", encoding="utf-8")
    monkeypatch.setenv("JMD_ENV_FILE", str(keys))
    assert load_llm_keys() == ["GROQ_API_KEY"]
    assert os.environ["GROQ_API_KEY"] == "from-file"
    assert "UNRELATED" not in os.environ
