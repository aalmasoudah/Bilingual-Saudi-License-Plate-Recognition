import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def make_plan(total, seed, alphabet):
    if total <= 0 or total % 4000 or total // 800 > 9 * len(alphabet):
        raise ValueError(
            "Choose a multiple of 4000 within the single-digit, single-letter quota"
        )
    rng = random.Random(seed)
    counts = {1: total // 200, 2: total // 200, 3: total * 98 // 200}
    identities = []
    used = set()
    for letter_length, count in counts.items():
        group = []
        for digit_length in range(1, 5):
            target = count // 4
            pools = [[] for _ in range(letter_length)]
            made = 0
            while made < target:
                chars = []
                for pool in pools:
                    if not pool:
                        pool.extend(alphabet)
                        rng.shuffle(pool)
                    chars.append(pool.pop())
                letters = "".join(chars)
                low = 1 if digit_length == 1 else 10 ** (digit_length - 1)
                upper = 10**digit_length
                available = None
                for _ in range(100):
                    digits = str(rng.randrange(low, upper))
                    if digits + letters not in used:
                        available = digits
                        break
                if available is None:
                    continue
                identity = available + letters
                used.add(identity)
                group.append({"identity": identity, "digits": available, "letters": letters})
                made += 1
        rng.shuffle(group)
        validation_count = count // 10
        for i, item in enumerate(group):
            item["split"] = "validation" if i < validation_count else "train"
        identities.extend(group)
    rng.shuffle(identities)
    # Keep both layouts of the same plate in the same split.
    jobs = []
    for i, item in enumerate(identities):
        for layout in ("long", "compact"):
            jobs.append(
                dict(
                    item,
                    layout=layout,
                    image=f"images/{item['split']}/{i // 500:03d}/{layout}_{item['identity']}.png",
                )
            )
    assert len(jobs) == total
    assert len(used) == total // 2
    assert Counter(len(j["letters"]) for j in jobs) == {
        1: total // 100,
        2: total // 100,
        3: total * 98 // 100,
    }
    assert Counter(len(j["digits"]) for j in jobs) == {n: total // 4 for n in range(1, 5)}
    assert (
        len(
            {j["identity"] for j in jobs if j["split"] == "train"}
            & {j["identity"] for j in jobs if j["split"] == "validation"}
        )
        == 0
    )
    return jobs


@lru_cache(maxsize=256)
def load_asset(path, mode):
    with Image.open(path) as image:
        return image.convert(mode)


@lru_cache(maxsize=4096)
def resized_mask(path, width, height):
    return load_asset(path, "L").resize((width, height), Image.Resampling.LANCZOS)


def fit_asset(canvas, asset, box):
    x0, y0, x1, y1 = map(round, box)
    asset = ImageOps.contain(asset, (x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    canvas.paste(
        asset,
        (x0 + (x1 - x0 - asset.width) // 2, y0 + (y1 - y0 - asset.height) // 2),
        asset.getchannel("A"),
    )


def badge(canvas, assets, layout, left, right):
    w, h = canvas.size
    pw = right - left
    if layout == "long":
        boxes = {
            "emblem": (0.30, 0.05, 0.70, 0.34),
            "country": (0.12, 0.36, 0.88, 0.46),
            "KSA": (0.15, 0.51, 0.85, 0.65),
            "hologram": (0.12, 0.74, 0.49, 0.83),
        }
        circle = (0.76, 0.79, 0.14)
    else:
        boxes = {
            "emblem": (0.18, 0.04, 0.82, 0.22),
            "country": (0.08, 0.24, 0.92, 0.29),
            "K": (0.28, 0.32, 0.72, 0.44),
            "S": (0.28, 0.46, 0.72, 0.58),
            "A": (0.28, 0.60, 0.72, 0.72),
            "hologram": (0.12, 0.76, 0.88, 0.82),
        }
        circle = (0.5, 0.91, 0.30)
    for name, (x0, y0, x1, y1) in boxes.items():
        fit_asset(canvas, assets[name], (left + x0 * pw, y0 * h, left + x1 * pw, y1 * h))
    cx, cy, r = circle
    cx = left + cx * pw
    cy *= h
    r = min(r * pw, h * 0.065 if layout == "compact" else h * 0.10)
    ImageDraw.Draw(canvas).ellipse((cx - r, cy - r, cx + r, cy + r), fill="#141414")


def centers(library, layout, category, count):
    available = [
        library["positions"].get(f"{layout}/{script}_{category}/{count}")
        for script in ["en", "ar"]
    ]
    available = [v for v in available if v and v["n"] >= 3]
    if available:
        values = np.average(
            [v["median"] for v in available], axis=0, weights=[v["n"] for v in available]
        ).tolist()
        return values
    base = library["positions"].get(f"{layout}/en_{category}/3")
    step = float(np.median(np.diff(base["median"]))) if base else 1 / max(count, 3)
    return [0.5 + (i - (count - 1) / 2) * step for i in range(count)]


def vertical_metrics(library, layout, script, category, token):
    stats = library["glyphs"][f"{layout}/{script}/{token}"]["stats"]
    if script == "en" or (category == "digits" and token not in "05"):
        symbols = "0123456789" if category == "digits" else "".join(library["arabic_mapping"])
        if script == "ar":
            symbols = "12346789"
        groups = [library["glyphs"][f"{layout}/{script}/{s}"] for s in symbols]
        weights = [min(20, g["observations"]) for g in groups]
        height = float(
            np.average([g["stats"]["height_row"]["median"] for g in groups], weights=weights)
        )
        cy = float(
            np.average(
                [g["stats"]["center_y_row"]["median"] for g in groups], weights=weights
            )
        )
        return height, cy
    return stats["height_row"]["median"], stats["center_y_row"]["median"]


def render(library, root, layout, digits, letters, width):
    profile = library["layouts"][layout]
    height = round(width / profile["aspect"]["median"])
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    left, right = [round(s["median"] * width) for s in profile["dividers"]]
    mid = round(profile["mid"]["median"] * height)
    line = max(2, round(height * 0.008))
    border = max(3, round(height * 0.011))
    draw.rounded_rectangle(
        (2, 2, width - 3, height - 3),
        radius=round(height * 0.035),
        outline="#222222",
        width=border,
    )
    for x in [left, right]:
        draw.line((x, 4, x, height - 5), fill="#333333", width=line)
    if layout == "long":
        draw.line((4, mid, left, mid), fill="#333333", width=line)
        draw.line((right, mid, width - 5, mid), fill="#333333", width=line)
        badge_left, badge_right = left, right
    else:
        draw.line((4, mid, right, mid), fill="#333333", width=line)
        badge_left, badge_right = right, width - 3
    assets = {
        name: load_asset(str(root / file), "RGBA")
        for name, file in library["badge_assets"].items()
    }
    badge(canvas, assets, layout, badge_left, badge_right)
    padx = round(width * 0.013)
    pady = round(height * 0.035)
    xfields = {
        "digits": (padx, left - padx),
        "letters": (right + padx, width - padx)
        if layout == "long"
        else (left + padx, right - padx),
    }
    for category, tokens in [("digits", digits), ("letters", letters)]:
        x0, x1 = xfields[category]
        xs = centers(library, layout, category, len(tokens))
        for script, (y0, y1) in [
            ("ar", (pady, mid - pady)),
            ("en", (mid + pady, height - pady)),
        ]:
            rowh = y1 - y0
            for slot, token in enumerate(tokens):
                key = f"{layout}/{script}/{token}"
                record = library["glyphs"][key]
                stats = record["stats"]
                relative_h, relative_y = vertical_metrics(
                    library, layout, script, category, token
                )
                gh = rowh * relative_h
                gw = gh * stats["aspect"]["median"]
                cx = x0 + xs[slot] * (x1 - x0)
                cy = y0 + relative_y * rowh
                minx = x0 if slot == 0 else x0 + (xs[slot - 1] + xs[slot]) / 2 * (x1 - x0)
                maxx = (
                    x1
                    if slot == len(tokens) - 1
                    else x0 + (xs[slot] + xs[slot + 1]) / 2 * (x1 - x0)
                )
                fit = min(1, (maxx - minx) * 0.90 / max(gw, 1), (rowh - 2) / max(gh, 1))
                gw = max(2, round(gw * fit))
                gh = max(2, round(gh * fit))
                x = max(round(minx + 1), min(round(cx - gw / 2), round(maxx - gw - 1)))
                y = max(y0 + 1, min(round(cy - gh / 2), y1 - gh - 1))
                mask = resized_mask(str(root / record["mask"]), gw, gh)
                canvas.paste((18, 18, 18), (x, y), mask)

    size = (256, 128)
    resized = ImageOps.contain(canvas, size, Image.Resampling.LANCZOS)
    dx = (size[0] - resized.width) // 2
    dy = (size[1] - resized.height) // 2
    # Add padding so the plate keeps its shape.
    result = Image.new("RGB", size, (133, 133, 133))
    result.paste(resized, (dx, dy))
    return result


def generate_one(job, library, root, output):
    image = render(library, root, job["layout"], job["digits"], job["letters"], 1400)
    path = output / job["image"]
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)
    ar_digits = "".join(chr(0x660 + int(c)) for c in job["digits"])
    ar_letters = [library["arabic_mapping"][c] for c in job["letters"]]
    return dict(
        job,
        latin_text=job["digits"] + job["letters"],
        digits_arabic_visual_ltr=ar_digits,
        arabic_letter_tokens_visual_ltr=json.dumps(ar_letters, ensure_ascii=False),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def generate(root, output, count=100000, seed=42):
    library = json.loads((root / "library.json").read_text(encoding="utf-8"))
    jobs = make_plan(count, seed, list(library["arabic_mapping"]))
    output.mkdir(parents=True, exist_ok=False)
    for split in ("train", "validation"):
        with (output / f"{split}.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = None
            for job in jobs:
                if job["split"] != split:
                    continue
                row = generate_one(job, library, root, output)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path, help="Folder with library.json and masks")
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.library, args.output, args.count, args.seed)
