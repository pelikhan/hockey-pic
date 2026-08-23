# Hockey Pic

Local, macOS-only processing for Canon DSLR photos of youth hockey. Hockey Pic
converts Canon RAW files, asks a vision-language model served by
[oMLX](https://github.com/jundot/omlx) to identify the hockey action and visible
jersey, maps that jersey to a local roster, measures technical image quality,
and stores searchable tags in SQLite. Photos and metadata never need to leave
the Mac.

## What it records

- Player name (mapped locally from team and jersey number)
- Action tags such as skating, shooting, passing, checking, save, celebration
- Technical and overall quality, including sharpness, exposure, and composition
- Model-assessed composition and "coolness"
- Caption, confidence, review status, and the original file hash

Player identification deliberately uses jersey number plus team rather than
facial recognition. This is more reliable for helmeted players and avoids
creating a biometric database of minors. Keep the roster and photo library on
encrypted storage and obtain the appropriate team/parental consent.

## Requirements

- Apple Silicon Mac with macOS 15 or newer (64 GB unified memory recommended)
- Python 3.11-3.13
- oMLX with dedicated vision-language and optional OCR models available at
  `http://127.0.0.1:8000/v1`

In the oMLX dashboard, download a capable MLX VLM and set its API alias to
`hockey-vlm`. A Qwen-VL model in the 7B-32B range is a practical fit for a
64 GB Mac. For more accurate jersey reading, install a dedicated OCR model
(DeepSeek-OCR, DOTS-OCR, or GLM-OCR) with the alias `hockey-ocr`.

## Setup

```bash
brew install python@3.13 libraw
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e .
cp config.example.toml config.toml
cp roster.example.csv roster.csv
```

Edit `roster.csv`. Team names must match the values you configure in
`config.toml`; jersey numbers only need to be unique within a team.

```bash
# Copy the API key shown in the local oMLX dashboard. It never leaves this Mac.
# Only when authentication is enabled in oMLX:
export OMLX_API_KEY='your-local-omlx-key'

# Confirm oMLX and the configured VLM are reachable
hockey-pic doctor --config config.toml

# Process a folder recursively (CR2, CR3, JPG, JPEG, PNG, HEIC, and TIFF)
hockey-pic analyze ~/Pictures/Hockey/Game-2026-08-22 --config config.toml

# Re-run failed or intentionally reprocessable photos
hockey-pic analyze ~/Pictures/Hockey/Game-2026-08-22 \
  --config config.toml --force

# Export metadata for Lightroom, Finder workflows, or a spreadsheet
hockey-pic export results.csv --config config.toml
```

Converted previews, the SQLite database, and exports remain under the local
`data/` directory by default. Originals are only read, never changed.

## Apple container

This is the recommended setup when Python is not installed on the Mac. It uses
Apple's `container` CLI and an ARM64 Python image; oMLX continues to run natively
on macOS so it can use MLX and unified memory.

Apple container 1.2 or newer and macOS 26 are required. First create Apple's
localhost bridge so the Linux VM can reach the oMLX endpoint that is bound to
`127.0.0.1`:

```bash
sudo container system dns create host.container.internal \
  --localhost 203.0.113.113
```

Apple notes that this localhost bridge disables Private Relay while configured,
and its packet-filter rule must be recreated after a Mac restart.

Build the local ARM64 image:

```bash
container system start
sh scripts/build-container.sh
```

Prepare the local configuration once:

```bash
cp config.example.toml config.toml
cp roster.example.csv roster.csv
```

Process a directory. The helper mounts originals read-only and persists only the
database and previews under `data/`:

```bash
sh scripts/run-container.sh ~/Pictures/Hockey/Game-2026-08-22
```

Pass `--force` after the photo path to reprocess unchanged photos. Inside this
container only, `OMLX_BASE_URL` is set to
`http://host.container.internal:8000/v1`; the native endpoint remains
`http://127.0.0.1:8000/v1` on the Mac.

## Configuration

See [`config.example.toml`](config.example.toml). Important settings:

- `omlx.model`: exact model ID or alias shown by `GET /v1/models`
- `omlx.ocr_model`: optional dedicated OCR alias used only as a fallback
- `OMLX_API_KEY`: optional key when authentication is enabled in oMLX
- `analysis.teams`: team labels/colors supplied to the VLM
- `analysis.max_dimension`: preview size sent to the VLM
- `analysis.timeout_seconds`: increase for larger models or first-load latency
- `analysis.minimum_technical_quality`: reject unusable frames before AI inference
- `storage.database`: local SQLite file

The pipeline validates model output rather than trusting arbitrary tags. A
player is assigned only when team and jersey number uniquely match the roster;
otherwise the record is marked for human review.

The inference path is intentionally tiered for efficiency: NumPy performs
sharpness/exposure scoring first, the primary VLM handles action and aesthetics,
and the dedicated OCR model runs only when the VLM does not resolve every
visible jersey. This keeps specialized work on native MLX models while avoiding
unnecessary second-model inference.

For privacy, configuration rejects any oMLX URL that is not a loopback address
(`127.0.0.1`, `::1`, or `localhost`) or Apple's dedicated
`host.container.internal` bridge.