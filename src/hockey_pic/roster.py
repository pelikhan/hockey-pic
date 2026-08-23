from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Player:
    team: str
    jersey_number: str
    name: str


def load_roster(path: Path) -> dict[tuple[str, str], Player]:
    players: dict[tuple[str, str], Player] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row_number, row in enumerate(csv.DictReader(file), start=2):
            try:
                player = Player(
                    team=row["team"].strip(),
                    jersey_number=_normalize_number(row["jersey_number"]),
                    name=row["player_name"].strip(),
                )
            except (KeyError, AttributeError) as error:
                raise ValueError(f"Invalid roster row {row_number}") from error
            key = (_normalize_team(player.team), player.jersey_number)
            if not all((player.team, player.jersey_number, player.name)):
                raise ValueError(f"Roster row {row_number} has an empty field")
            if key in players:
                raise ValueError(
                    f"Duplicate roster entry for {player.team} #{player.jersey_number}"
                )
            players[key] = player
    return players


def find_player(
    players: dict[tuple[str, str], Player],
    team: str | None,
    jersey_number: str | int | None,
) -> Player | None:
    if not team or jersey_number is None:
        return None
    return players.get((_normalize_team(team), _normalize_number(str(jersey_number))))


def _normalize_team(value: str) -> str:
    return " ".join(value.casefold().split())


def _normalize_number(value: str) -> str:
    normalized = value.strip().lstrip("0")
    return normalized or "0"
