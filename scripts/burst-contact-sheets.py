#!/usr/bin/env python3
"""Render burst-boundary contact sheets for hand labelling (requires Pillow).

Each row shows two adjacent-pair comparisons: previous frame, pair index and gap
in ms (red), current frame. Record judgements as "<index> S" (same play) or
"<index> D" (different play) lines for `scripts/burst-labels.mjs build`.

    python3 scripts/burst-contact-sheets.py --dir GAME --pairs pairs.json \
        --min 120 --max 3000 [--sample 96 --seed 1] --out /private/sheets
"""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

W, H, LABEL, ROWS = 210, 140, 70, 12


def font():
    for candidate in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(candidate, 18)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min", type=float, default=120, help="exclusive lower gap bound (ms)")
    parser.add_argument("--max", type=float, default=3000, help="inclusive upper gap bound (ms)")
    parser.add_argument("--prefix", default="sheet")
    parser.add_argument("--sample", type=int, help="render a random sample of this many pairs")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    root, out = os.path.realpath(args.dir), os.path.realpath(args.out)
    if out == root or out.startswith(root + os.sep):
        raise SystemExit("Write sheets outside the photo directory.")
    os.makedirs(out, exist_ok=True)
    pairs = json.load(open(args.pairs))
    selected = [(k, p) for k, p in enumerate(pairs)
                if p["gapMs"] is not None and args.min < p["gapMs"] <= args.max]
    if args.sample is not None and args.sample < len(selected):
        selected = sorted(random.Random(args.seed).sample(selected, args.sample), key=lambda item: item[0])
    label_font = font()

    def thumb(relative):
        image = Image.open(os.path.join(root, relative))
        image.draft("RGB", (W * 2, H * 2))
        image = image.convert("RGB")
        image.thumbnail((W, H))
        return image

    per_sheet = ROWS * 2

    def render(sheet):
        chunk = selected[sheet * per_sheet:(sheet + 1) * per_sheet]
        canvas = Image.new("RGB", ((2 * W + LABEL) * 2 + 20, (H + 6) * ROWS), "white")
        draw = ImageDraw.Draw(canvas)
        for j, (index, pair) in enumerate(chunk):
            x, y = (j % 2) * (2 * W + LABEL + 20), (j // 2) * (H + 6)
            canvas.paste(thumb(pair["previous"]), (x, y))
            canvas.paste(thumb(pair["current"]), (x + W + LABEL, y))
            draw.text((x + W + 4, y + 30), str(index), fill="black", font=label_font)
            draw.text((x + W + 4, y + 70), str(round(pair["gapMs"])), fill="red", font=label_font)
        path = os.path.join(out, f"{args.prefix}-{sheet:03d}.jpg")
        if os.path.exists(path):
            raise SystemExit(f"Refusing to overwrite {os.path.basename(path)}.")
        canvas.save(path, quality=75)

    count = (len(selected) + per_sheet - 1) // per_sheet
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(render, range(count)))
    print(json.dumps({"pairs": len(selected), "sheets": count}))


if __name__ == "__main__":
    main()
