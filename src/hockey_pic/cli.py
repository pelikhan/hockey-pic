from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import platform
import sys

from .config import Settings, load_settings
from .database import connect, export_csv, is_current, save_result
from .images import discover_images, file_sha256, prepare_preview
from .omlx import DetectedPlayer, OmlxClient, VisionResult
from .roster import Player, find_player, load_roster


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.config)
        if args.command == "doctor":
            return _doctor(settings)
        if args.command == "analyze":
            return _analyze(settings, args.input, args.force)
        if args.command == "export":
            return _export(settings, args.output)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hockey-pic", description="Analyze Canon hockey photos locally with oMLX"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="check local configuration and oMLX")
    _config_argument(doctor)

    analyze = subparsers.add_parser("analyze", help="analyze a photo or directory")
    analyze.add_argument("input", type=Path)
    analyze.add_argument("--force", action="store_true", help="reanalyze unchanged photos")
    _config_argument(analyze)

    export = subparsers.add_parser("export", help="export all metadata to CSV")
    export.add_argument("output", type=Path)
    _config_argument(export)
    return parser


def _config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path("config.toml"))


def _doctor(settings: Settings) -> int:
    native_mac = platform.system() == "Darwin" and platform.machine() == "arm64"
    apple_container = os.environ.get("HOCKEY_PIC_APPLE_CONTAINER") == "1"
    if not native_mac and not apple_container:
        raise RuntimeError("Hockey Pic supports Apple Silicon macOS only")
    if not settings.roster_path.is_file():
        raise RuntimeError(f"Roster not found: {settings.roster_path}")
    roster = load_roster(settings.roster_path)
    models = OmlxClient(settings).available_models()
    if settings.model not in models:
        raise RuntimeError(
            f"Model {settings.model!r} is not served by oMLX; available: {', '.join(models)}"
        )
    if settings.ocr_model and settings.ocr_model not in models:
        raise RuntimeError(
            f"OCR model {settings.ocr_model!r} is not served by oMLX; "
            f"available: {', '.join(models)}"
        )
    print(f"Ready: Apple Silicon, {len(roster)} players, model {settings.model}")
    return 0


def _analyze(settings: Settings, root: Path, force: bool) -> int:
    images = discover_images(root)
    if not images:
        raise RuntimeError(f"No supported images found under {root}")

    roster = load_roster(settings.roster_path)
    client = OmlxClient(settings)
    connection = connect(settings.database_path)
    succeeded = failed = skipped = 0

    for index, source in enumerate(images, start=1):
        try:
            source_hash = file_sha256(source)
            if not force and is_current(connection, source, source_hash):
                skipped += 1
                print(f"[{index}/{len(images)}] skip {source.name}")
                continue
            preview_name = hashlib.sha256(str(source).encode()).hexdigest()[:16] + ".jpg"
            preview = settings.preview_directory / preview_name
            metrics = prepare_preview(source, preview, settings.max_dimension)
            used_ocr = False
            ai_eligible = (
                metrics.technical_quality >= settings.minimum_technical_quality
            )
            if not ai_eligible:
                result = VisionResult(
                    players=(),
                    actions=("unknown",),
                    caption="Rejected locally because technical quality was too low.",
                    composition_score=0,
                    coolness_score=0,
                    confidence=1,
                    needs_review=True,
                )
            else:
                result = client.analyze(preview)

            detected_players = result.players
            players = _resolve_players(roster, detected_players)
            if ai_eligible and settings.ocr_model and (
                not players or any(player is None for player, *_ in players)
            ):
                detected_players = _merge_players(
                    detected_players, client.read_jerseys(preview)
                )
                players = _resolve_players(roster, detected_players)
                used_ocr = True
            save_result(
                connection,
                source,
                source_hash,
                preview,
                metrics,
                result,
                players,
                settings.model
                + (f"+{settings.ocr_model}" if used_ocr else ""),
            )
            succeeded += 1
            names = [player.name for player, *_ in players if player]
            identity = ", ".join(names) if names else "review needed"
            print(
                f"[{index}/{len(images)}] {source.name}: {identity}; "
                f"{', '.join(result.actions)}; coolness {result.coolness_score:.0f}"
            )
        except (OSError, RuntimeError, ValueError) as error:
            failed += 1
            print(f"[{index}/{len(images)}] FAILED {source.name}: {error}", file=sys.stderr)

    print(f"Complete: {succeeded} analyzed, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


def _export(settings: Settings, output: Path) -> int:
    count = export_csv(connect(settings.database_path), output.expanduser().resolve())
    print(f"Exported {count} photos to {output}")
    return 0


def _resolve_players(
    roster: dict[tuple[str, str], Player],
    detected_players: tuple[DetectedPlayer, ...],
) -> list[tuple[Player | None, str | None, str | None, float, bool]]:
    return [
        (
            find_player(roster, detected.team, detected.jersey_number),
            detected.team,
            detected.jersey_number,
            detected.confidence,
            detected.primary,
        )
        for detected in detected_players
    ]


def _merge_players(
    vision_players: tuple[DetectedPlayer, ...],
    ocr_players: tuple[DetectedPlayer, ...],
) -> tuple[DetectedPlayer, ...]:
    merged: dict[tuple[str, str], DetectedPlayer] = {}
    for player in vision_players + ocr_players:
        key = (
            (player.team or "").casefold().strip(),
            (player.jersey_number or "").lstrip("0"),
        )
        current = merged.get(key)
        if current is None or player.confidence > current.confidence:
            merged[key] = player
    return tuple(merged.values())


if __name__ == "__main__":
    raise SystemExit(main())
