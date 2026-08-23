from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib
from urllib.parse import urlparse


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    ocr_model: str | None
    api_key: str
    teams: tuple[str, ...]
    max_dimension: int
    timeout_seconds: int
    minimum_technical_quality: float
    roster_path: Path
    database_path: Path
    preview_directory: Path


def load_settings(path: Path) -> Settings:
    config_path = path.expanduser().resolve()
    with config_path.open("rb") as file:
        data = tomllib.load(file)

    root = config_path.parent
    omlx = data["omlx"]
    analysis = data["analysis"]
    roster = data["roster"]
    storage = data["storage"]

    base_url = os.environ.get("OMLX_BASE_URL", str(omlx["base_url"])).rstrip("/")
    parsed_url = urlparse(base_url)
    if parsed_url.scheme != "http" or parsed_url.hostname not in {
        "127.0.0.1",
        "::1",
        "host.container.internal",
        "localhost",
    }:
        raise ValueError(
            "omlx.base_url must use loopback or Apple's host.container.internal"
        )

    max_dimension = int(analysis.get("max_dimension", 1600))
    if not 512 <= max_dimension <= 4096:
        raise ValueError("analysis.max_dimension must be between 512 and 4096")
    minimum_quality = float(analysis.get("minimum_technical_quality", 12))
    if not 0 <= minimum_quality <= 100:
        raise ValueError(
            "analysis.minimum_technical_quality must be between 0 and 100"
        )

    return Settings(
        base_url=base_url,
        model=str(omlx["model"]),
        ocr_model=str(omlx.get("ocr_model", "")).strip() or None,
        api_key=os.environ.get("OMLX_API_KEY", str(omlx.get("api_key", ""))),
        teams=tuple(str(team) for team in analysis.get("teams", [])),
        max_dimension=max_dimension,
        timeout_seconds=int(analysis.get("timeout_seconds", 180)),
        minimum_technical_quality=minimum_quality,
        roster_path=_relative_path(root, roster["path"]),
        database_path=_relative_path(root, storage["database"]),
        preview_directory=_relative_path(root, storage["preview_directory"]),
    )


def _relative_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()
