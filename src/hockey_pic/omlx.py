from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import Settings


ALLOWED_ACTIONS = {
    "battle",
    "celebration",
    "checking",
    "faceoff",
    "goal",
    "goalie_save",
    "passing",
    "portrait",
    "shooting",
    "skating",
    "stickhandling",
    "team",
    "unknown",
}


@dataclass(frozen=True)
class DetectedPlayer:
    team: str | None
    jersey_number: str | None
    confidence: float
    primary: bool


@dataclass(frozen=True)
class VisionResult:
    players: tuple[DetectedPlayer, ...]
    actions: tuple[str, ...]
    caption: str
    composition_score: float
    coolness_score: float
    confidence: float
    needs_review: bool


class OmlxClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    def available_models(self) -> list[str]:
        response = self._request("GET", "/models")
        return [str(item["id"]) for item in response.get("data", [])]

    def analyze(self, image_path: Path) -> VisionResult:
        image = _encoded_image(image_path)
        team_context = "\n".join(f"- {team}" for team in self.settings.teams) or "- Unknown teams"
        prompt = f"""Analyze this youth hockey photograph. Return JSON only.

Known teams:
{team_context}

Schema:
{{
  "players": [
    {{
      "team": "exact known team name or null",
      "jersey_number": "visibly readable number as a string or null",
      "confidence": 0-1,
      "primary": true
    }}
  ],
  "actions": ["one or more allowed actions"],
  "caption": "one factual sentence without guessing identity",
  "composition_score": 0-100,
  "coolness_score": 0-100,
  "confidence": 0-1,
  "needs_review": true
}}

Allowed actions: {", ".join(sorted(ALLOWED_ACTIONS))}.
List every player whose jersey number is visibly readable, with at most one
primary player (the clearest action subject). Never infer an obscured number.
Mark needs_review true when team, number, or action is uncertain. Coolness
reflects peak action, emotion, rarity, and visual impact. Composition reflects
framing, subject separation, moment, and clutter."""

        payload = {
            "model": self.settings.model,
            "temperature": 0.1,
            "max_tokens": 500,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                        },
                    ],
                }
            ],
        }
        response = self._request("POST", "/chat/completions", payload)
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("oMLX returned an unexpected response") from error
        return _parse_result(content)

    def read_jerseys(self, image_path: Path) -> tuple[DetectedPlayer, ...]:
        if not self.settings.ocr_model:
            return ()
        team_context = "\n".join(f"- {team}" for team in self.settings.teams)
        prompt = f"""Read only clearly visible hockey jersey numbers in this image.
Use jersey text, colors, and logos to select an exact team from this list:
{team_context}

Return JSON only:
{{"players":[{{"team":"exact team or null","jersey_number":"number or null",
"confidence":0-1,"primary":false}}]}}
Do not guess obscured digits. Return an empty players list when no number is
readable."""
        payload = {
            "model": self.settings.ocr_model,
            "temperature": 0,
            "max_tokens": 300,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                + _encoded_image(image_path)
                            },
                        },
                    ],
                }
            ],
        }
        response = self._request("POST", "/chat/completions", payload)
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("oMLX OCR model returned an unexpected response") from error
        return _parse_players(content)

    def _request(
        self, method: str, endpoint: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = "Bearer " + self.settings.api_key
        request = Request(
            f"{self.settings.base_url}{endpoint}",
            data=body,
            method=method,
            headers=headers,
        )
        try:
            with urlopen(request, timeout=self.settings.timeout_seconds) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"oMLX HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise RuntimeError(f"Cannot connect to oMLX at {self.settings.base_url}") from error


def _parse_result(content: str | list[dict[str, Any]]) -> VisionResult:
    if isinstance(content, list):
        content = "".join(
            str(item.get("text", "")) for item in content if item.get("type") == "text"
        )
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError("Vision model did not return a JSON object")
    data = json.loads(match.group())

    actions = tuple(
        action
        for action in (str(value).strip().casefold() for value in data.get("actions", []))
        if action in ALLOWED_ACTIONS
    )
    if not actions:
        actions = ("unknown",)

    players = _players_from_data(data)
    primary_count = sum(player.primary for player in players)
    incomplete_player = any(
        not player.team or not player.jersey_number for player in players
    )
    return VisionResult(
        players=players,
        actions=actions,
        caption=str(data.get("caption", "")).strip()[:1000],
        composition_score=_score(data.get("composition_score")),
        coolness_score=_score(data.get("coolness_score")),
        confidence=_confidence(data.get("confidence")),
        needs_review=(
            bool(data.get("needs_review", True))
            or primary_count > 1
            or incomplete_player
        ),
    )


def _parse_players(content: str | list[dict[str, Any]]) -> tuple[DetectedPlayer, ...]:
    if isinstance(content, list):
        content = "".join(
            str(item.get("text", "")) for item in content if item.get("type") == "text"
        )
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError("OCR model did not return a JSON object")
    return _players_from_data(json.loads(match.group()))


def _players_from_data(data: dict[str, Any]) -> tuple[DetectedPlayer, ...]:
    players_data = data.get("players", [])
    if not isinstance(players_data, list):
        raise ValueError("Vision model players field is not a list")
    return tuple(
        DetectedPlayer(
            team=_nullable_string(player.get("team")),
            jersey_number=_nullable_string(player.get("jersey_number")),
            confidence=_confidence(player.get("confidence")),
            primary=bool(player.get("primary", False)),
        )
        for player in players_data
        if isinstance(player, dict)
    )


def _nullable_string(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value).strip()
    return result or None


def _score(value: Any) -> float:
    return round(max(0.0, min(100.0, float(value))), 1)


def _confidence(value: Any) -> float:
    return round(max(0.0, min(1.0, float(value))), 3)


def _encoded_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")
