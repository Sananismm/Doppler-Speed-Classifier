from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: str | Path) -> str | None:
    try:
        value = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        return value or None
    except Exception:
        return None


def package_versions(names: list[str]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in names:
        try:
            module = __import__(name)
            result[name] = str(getattr(module, "__version__", "installed"))
        except Exception:
            result[name] = None
    return result


def make_run_metadata(config: dict[str, Any], run_dir: str | Path, dataset_path: str | Path | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    root = Path(config["project_root"])
    result: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(root),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": package_versions(["numpy", "pandas", "h5py", "sklearn", "scipy", "matplotlib", "tensorflow"]),
        "config_path": str(Path(config.get("_config_path", "")).relative_to(root)) if config.get("_config_path") else None,
        "run_dir": str(Path(run_dir).resolve().relative_to(root)) if Path(run_dir).resolve().is_relative_to(root.resolve()) else str(Path(run_dir).resolve()),
        "source_dataset": str(Path(dataset_path).resolve().relative_to(root)) if dataset_path and Path(dataset_path).resolve().is_relative_to(root.resolve()) else str(dataset_path) if dataset_path else None,
        "source_dataset_sha256": sha256_file(dataset_path) if dataset_path else None,
        "config": config,
    }
    if extra:
        result.update(extra)
    return result


def write_run_metadata(path: str | Path, metadata: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str), encoding="utf-8")
