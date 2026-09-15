from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(repo: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def redact(value: Any) -> Any:
    """Recursively redact secret-looking mapping fields before persistence."""
    if isinstance(value, dict):
        return {
            key: (
                "<redacted>"
                if not isinstance(item, (bool, type(None)))
                and any(marker in key.upper() for marker in SECRET_MARKERS)
                else redact(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def base_manifest(*, root: Path, config_path: Path) -> dict[str, Any]:
    upstream = root / "vendor" / "TradingAgents"
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_revision": git_revision(root),
        "tradingagents_revision": git_revision(upstream),
        "config_path": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
        },
    }


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(redact(payload), ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
