from __future__ import annotations

import csv
from pathlib import Path
import sqlite3
from typing import Any, Iterable

from .images import ImageMetrics
from .omlx import VisionResult
from .roster import Player


SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY,
    source_path TEXT NOT NULL UNIQUE,
    source_sha256 TEXT NOT NULL,
    preview_path TEXT NOT NULL,
    analyzed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    sharpness REAL NOT NULL,
    exposure REAL NOT NULL,
    technical_quality REAL NOT NULL,
    overall_quality REAL NOT NULL,
    actions TEXT NOT NULL,
    caption TEXT NOT NULL,
    composition_score REAL NOT NULL,
    coolness_score REAL NOT NULL,
    confidence REAL NOT NULL,
    needs_review INTEGER NOT NULL,
    model TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS photos_coolness ON photos(coolness_score DESC);
CREATE TABLE IF NOT EXISTS photo_players (
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    team TEXT,
    jersey_number TEXT,
    player_name TEXT,
    confidence REAL NOT NULL,
    is_primary INTEGER NOT NULL,
    PRIMARY KEY (photo_id, team, jersey_number)
);
CREATE INDEX IF NOT EXISTS photo_players_name ON photo_players(player_name);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    return connection


def is_current(connection: sqlite3.Connection, path: Path, sha256: str) -> bool:
    row = connection.execute(
        "SELECT source_sha256 FROM photos WHERE source_path = ?", (str(path),)
    ).fetchone()
    return bool(row and row["source_sha256"] == sha256)


def save_result(
    connection: sqlite3.Connection,
    source: Path,
    sha256: str,
    preview: Path,
    metrics: ImageMetrics,
    result: VisionResult,
    players: list[tuple[Player | None, str | None, str | None, float, bool]],
    model: str,
) -> None:
    needs_review = (
        result.needs_review
        or not players
        or any(player is None for player, *_ in players)
    )
    overall_quality = round(
        0.6 * metrics.technical_quality + 0.4 * result.composition_score, 1
    )
    connection.execute(
        """
        INSERT INTO photos (
            source_path, source_sha256, preview_path, width, height, sharpness,
            exposure, technical_quality, overall_quality, actions, caption,
            composition_score, coolness_score, confidence,
            needs_review, model
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_path) DO UPDATE SET
            source_sha256=excluded.source_sha256,
            preview_path=excluded.preview_path,
            analyzed_at=CURRENT_TIMESTAMP,
            width=excluded.width,
            height=excluded.height,
            sharpness=excluded.sharpness,
            exposure=excluded.exposure,
            technical_quality=excluded.technical_quality,
            overall_quality=excluded.overall_quality,
            actions=excluded.actions,
            caption=excluded.caption,
            composition_score=excluded.composition_score,
            coolness_score=excluded.coolness_score,
            confidence=excluded.confidence,
            needs_review=excluded.needs_review,
            model=excluded.model
        """,
        (
            str(source),
            sha256,
            str(preview),
            metrics.width,
            metrics.height,
            metrics.sharpness,
            metrics.exposure,
            metrics.technical_quality,
            overall_quality,
            ",".join(result.actions),
            result.caption,
            result.composition_score,
            result.coolness_score,
            result.confidence,
            int(needs_review),
            model,
        ),
    )
    row = connection.execute(
        "SELECT id FROM photos WHERE source_path = ?", (str(source),)
    ).fetchone()
    if row is None:
        raise RuntimeError(f"Could not persist database record for {source}")
    photo_id = row["id"]
    connection.execute("DELETE FROM photo_players WHERE photo_id = ?", (photo_id,))
    connection.executemany(
        """
        INSERT INTO photo_players (
            photo_id, team, jersey_number, player_name, confidence, is_primary
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            (
                photo_id,
                team,
                jersey,
                player.name if player else None,
                confidence,
                int(primary),
            )
            for player, team, jersey, confidence, primary in players
        ),
    )
    connection.commit()


def export_csv(connection: sqlite3.Connection, destination: Path) -> int:
    rows: Iterable[sqlite3.Row] = connection.execute(
        """
        SELECT
            photos.*,
            GROUP_CONCAT(photo_players.player_name, '|') AS player_names,
            GROUP_CONCAT(
                photo_players.team || ' #' || photo_players.jersey_number, '|'
            ) AS detected_jerseys
        FROM photos
        LEFT JOIN photo_players ON photo_players.photo_id = photos.id
        GROUP BY photos.id
        ORDER BY photos.analyzed_at, photos.source_path
        """
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer: csv.DictWriter[str] | None = None
        for row in rows:
            record: dict[str, Any] = dict(row)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=record.keys())
                writer.writeheader()
            writer.writerow(record)
            count += 1
    return count
