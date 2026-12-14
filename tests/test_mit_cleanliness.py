"""Open-source MIT Repository Hygiene Gate:
Ensures zero committed API keys, private key material, local user paths, or proprietary
frontend/design/font assets, and verifies required legal notices and calibrated baselines.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = [
    re.compile(r"sk-ant-api03-[A-Za-z0-9_-]{20,}"),
    re.compile(r"sk-proj-[A-Za-z0-9_-]{20,}"),
    re.compile(r"xai-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"gho_[A-Za-z0-9]{30,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----"),
    re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+/"),
]

FORBIDDEN_SUFFIXES = {
    ".woff2", ".woff", ".otf", ".ttf",
    ".css", ".scss", ".tsx", ".jsx",
    ".glb", ".hdr", ".exr", ".webp", ".png",
}


def test_mit_repo_required_legal_and_baseline_files_present() -> None:
    for fname in ("LICENSE", "TRADEMARKS.md", "THIRD_PARTY_NOTICES.md", "README.md"):
        p = REPO_ROOT / fname
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty {fname}"
    assert "MIT License" in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")

    baselines_path = REPO_ROOT / "guard_check" / "models" / "baselines.json"
    assert baselines_path.exists()
    baselines = json.loads(baselines_path.read_text(encoding="utf-8"))
    models = baselines.get("models") or {}
    assert len(models) == 36, f"Expected 36 calibrated baseline models, got {len(models)}"


def test_mit_repo_zero_design_assets_or_secrets() -> None:
    assert not (REPO_ROOT / "web").exists(), "Frontend web/ directory must not exist in core engine repo"
    assert not (REPO_ROOT / "guard_check" / "render").exists(), "Card renderer must not exist in core engine repo"

    hits: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(REPO_ROOT))
        if rel.startswith((".git/", ".venv/", ".pytest_cache/")) or "__pycache__" in rel:
            continue
        if p.name.startswith("._"):
            hits.append(f"{rel}: AppleDouble metadata file forbidden")
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            hits.append(f"{rel}: binary/frontend/design asset forbidden in core engine repo")
            continue
        if rel == "tests/test_mit_cleanliness.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(f"{rel}: matched forbidden secret/path pattern {pat.pattern!r}")
    assert not hits, "MIT hygiene gate failed:\n" + "\n".join(hits)
