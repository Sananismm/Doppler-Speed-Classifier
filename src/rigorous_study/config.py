from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    base_name = config.pop("base_config", None)
    if base_name:
        base_path = path.parent / base_name
        config = _deep_merge(load_config(base_path), config)
    config["_config_path"] = str(path)
    config["project_root"] = str(project_root())
    return config


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    root = Path(config.get("project_root", project_root()))
    return (root / path).resolve()


def class_names(config: dict[str, Any]) -> list[str]:
    return [item["class_name"] for item in config["data"]["classes"]]


def class_boundaries_hz(config: dict[str, Any]) -> tuple[list[float], list[float]]:
    classes = config["data"]["classes"]
    fc = float(config["data"]["carrier_frequency_hz"])
    c = 299_792_458.0
    minimums = [abs(float(x["velocity_min_kmh"]) * 1000 / 3600 / c * fc) for x in classes]
    maximums = [abs(float(x["velocity_max_kmh"]) * 1000 / 3600 / c * fc) for x in classes]
    means = [abs(float(x["velocity_mean_kmh"]) * 1000 / 3600 / c * fc) for x in classes]
    boundaries = []
    for left, right in zip(classes[:-1], classes[1:]):
        left_max = abs(float(left["velocity_max_kmh"]) * 1000 / 3600 / c * fc)
        right_min = abs(float(right["velocity_min_kmh"]) * 1000 / 3600 / c * fc)
        boundaries.append((left_max + right_min) / 2.0)
    return boundaries, means


def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
