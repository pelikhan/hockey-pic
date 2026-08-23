import json
from pathlib import Path

from PIL import Image

from hockey_pic.images import discover_images, measure_quality
from hockey_pic.omlx import _parse_result
from hockey_pic.roster import Player, find_player


def test_roster_lookup_normalizes_team_and_number() -> None:
    player = Player("Falcons", "7", "Alex Example")
    players = {("falcons", "7"): player}
    assert find_player(players, " FALCONS ", "07") == player


def test_model_result_is_bounded_and_actions_are_filtered() -> None:
    result = _parse_result(
        "```json\n"
        + json.dumps(
            {
                "players": [
                    {
                        "team": "Falcons",
                        "jersey_number": 7,
                        "confidence": 1.5,
                        "primary": True,
                    }
                ],
                "actions": ["shooting", "invented"],
                "caption": "A player shoots.",
                "composition_score": 105,
                "coolness_score": -2,
                "confidence": 1.5,
                "needs_review": False,
            }
        )
        + "\n```"
    )
    assert result.actions == ("shooting",)
    assert result.players[0].jersey_number == "7"
    assert result.players[0].confidence == 1
    assert result.composition_score == 100
    assert result.coolness_score == 0
    assert result.confidence == 1


def test_quality_metrics_are_bounded() -> None:
    image = Image.new("RGB", (32, 32), (128, 128, 128))
    metrics = measure_quality(image)
    assert 0 <= metrics.sharpness <= 100
    assert 0 <= metrics.exposure <= 100
    assert 0 <= metrics.technical_quality <= 100


def test_discovery_only_returns_supported_files(tmp_path: Path) -> None:
    (tmp_path / "photo.CR3").touch()
    (tmp_path / "notes.txt").touch()
    assert discover_images(tmp_path) == [tmp_path / "photo.CR3"]
