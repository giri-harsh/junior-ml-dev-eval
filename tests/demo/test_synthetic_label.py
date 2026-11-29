"""A synthetic stand-in must never be presented as the real OpenML dataset."""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path

from scripts import build_frontend

REAL_CLAIMS = ("3 real OpenML datasets", "Three real tables", "These are real public datasets")


def _page(tmp_path: Path, synthetic: bool) -> tuple[str, dict[str, dict]]:
    data = tmp_path / "data"
    data.mkdir()
    entries = []
    for key in ("diabetes", "credit-g"):
        blob = b"a,b\n1,2\n"
        (data / f"{key}.csv").write_bytes(blob)
        entry = {"key": key, "rows": 1, "cols": 2, "bytes": len(blob)}
        entry["sha256"] = hashlib.sha256(blob).hexdigest()
        entries.append(entry)
    entries[0]["synthetic"] = synthetic
    (data / "manifest.json").write_text(json.dumps({"samples": entries}), encoding="utf-8")
    build_frontend.build(tmp_path / "out", data_dir=data)
    page = (tmp_path / "out" / "index.html").read_text(encoding="utf-8")
    found = re.search(r'id="info" hidden data-v="([^"]*)"', page)
    assert found
    info = json.loads(html.unescape(found.group(1)))
    return page, {s["key"]: s for s in info["samples"]}


def test_a_synthetic_sample_is_labelled_and_not_linked_to_openml(tmp_path: Path) -> None:
    page, cards = _page(tmp_path, synthetic=True)
    fake, real = cards["diabetes"], cards["credit-g"]
    for field in ("name", "title", "predicts", "blurb"):
        assert "synthetic" in fake[field].lower(), field
        assert "OpenML" not in fake[field] and "Pima diabetes (" not in fake[field], field
    assert fake["openml_id"] is None and fake["openml_url"] == ""
    assert real["openml_url"] == "https://www.openml.org/d/31"
    assert not [claim for claim in REAL_CLAIMS if claim in page]


def test_the_page_wording_is_unchanged_without_synthetic_samples(tmp_path: Path) -> None:
    page, cards = _page(tmp_path, synthetic=False)
    assert cards["diabetes"]["openml_url"] == "https://www.openml.org/d/37"
    assert all(claim in page for claim in REAL_CLAIMS)
