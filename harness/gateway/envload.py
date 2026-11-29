"""Load ONLY an allowlist of variables from a .env file into os.environ (never logged or copied).

The file is this repo's .env, or the one named by JMD_ENV_FILE. It may contain unrelated
credentials; everything outside ALLOWED is ignored.
"""

from __future__ import annotations

import os
from pathlib import Path

ALLOWED = ("GEMINI_API_KEY", "GROQ_API_KEY", "E2B_API_KEY")
REPO_ENV = Path(__file__).resolve().parents[2] / ".env"  # not relative to the working directory


def load_llm_keys(
    files: tuple[Path, ...] | None = None, allowed: tuple[str, ...] = ALLOWED
) -> list[str]:
    """Return the NAMES that are present after loading (values are never returned)."""
    if files is None:
        explicit = os.environ.get("JMD_ENV_FILE")
        files = (Path(explicit),) if explicit else (REPO_ENV,)
    for f in files:
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name, value = name.strip(), value.strip().strip('"').strip("'")
            if name in allowed and value and not os.environ.get(name):
                os.environ[name] = value
    return [n for n in allowed if os.environ.get(n)]
