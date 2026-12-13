import argparse
import csv
import json
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageOps

from model import ALPHABETS, targets

SEED = 20261127


def canonical(text):
    m = re.fullmatch(r"([0-9]+)([A-Z]+)", text)
    if not m:
        raise ValueError(text)
    # Ignore leading zeros only when comparing plate IDs.
    return str(int(m[1])) + m[2]


def check_splits(data):
    identities = {}
    hashes = {}
    for split, rows in data.items():
        if not rows:
            raise ValueError(f"Empty split {split}")
        identities[split] = {canonical(row["en"]) for row in rows}
        hashes[split] = {row["sha256"] for row in rows}
    for a, b in combinations(data, 2):
        if identities[a] & identities[b] or hashes[a] & hashes[b]:
            raise ValueError(f"Overlap between {a} and {b}")


def load_manifest(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    root = path.parent
    if path.name == "training_manifest.json" and root.name == "Data":
        root = root.parent
    for rows in data.values():
        for row in rows:
            row["image"] = str(root / row["image"])
    check_splits(data)
    return data


def clean(value):
    return "".join(value.split())


def read_real(csv_path):
    selected = []
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["review_status"] != "verified":
                continue
            en = clean(row["digits_latin"]) + clean(row["letters_latin"])
            ar = clean(row["digits_arabic"]) + clean(row["letters_arabic_visual_ltr"])
            if not re.fullmatch(r"[0-9]{1,4}[ABDEGHJKLNRSTUVXZ]{1,3}", en):
                raise ValueError("Invalid English label")
            if not ar or any(c not in ALPHABETS["ar"] for c in ar):
                raise ValueError("Invalid Arabic label")
            image = csv_path.parent / row["image_path"]
            with Image.open(image) as im:
                width, height = ImageOps.exif_transpose(im).size
            selected.append(
                dict(
                    image=str(image),
                    sha256=row["sha256"],
                    en=en,
                    ar=ar,
                    source="real",
                    identity=en,
                    cropped=row["cropped"].lower() == "true",
                    layout="long" if width / height >= 3 else "compact",
                )
            )
    return selected


def split_real(selected, previous, size=100):
    labels = defaultdict(set)
    for row in selected:
        labels[row["sha256"]].add((row["en"], row["ar"]))
    # Skip images that have conflicting labels.
    usable = [r for r in selected if len(labels[r["sha256"]]) == 1]
    seen_ids = {canonical(r["identity"]) for r in previous}
    seen_hashes = {r["sha256"] for r in previous}
    groups = defaultdict(list)
    for r in usable:
        groups[canonical(r["identity"])].append(r)
    eligible = [
        k
        for k, records in groups.items()
        if k not in seen_ids
        and not any(r["sha256"] in seen_hashes or r["cropped"] for r in records)
        and len({r["sha256"] for r in records}) == len(records)
    ]
    random.Random(SEED).shuffle(eligible)
    # Pick whole groups until we have enough validation images.
    choices = {0: ()}
    for identity in eligible:
        count = len(groups[identity])
        for n, previous in list(choices.items())[::-1]:
            if n + count <= size and n + count not in choices:
                choices[n + count] = previous + (identity,)
        if size in choices:
            break
    if size not in choices:
        raise ValueError(
            "Cannot create exactly the requested number of isolated validation images"
        )
    held_ids = set(choices[size])
    data = {
        "real_train": [r for r in usable if canonical(r["identity"]) not in held_ids],
        "real_validation": [r for r in usable if canonical(r["identity"]) in held_ids],
    }
    return data


def read_synthetic(folder, split, real_ids, allowed):
    rows = []
    with (folder / f"{split}.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            identity = row["identity"]
            if canonical(identity) in real_ids or (
                allowed is not None and identity not in allowed
            ):
                continue
            label = targets(identity)
            ar = row["digits_arabic_visual_ltr"] + "".join(
                json.loads(row["arabic_letter_tokens_visual_ltr"])
            )
            if label["ar"] != ar:
                raise ValueError("Inconsistent synthetic label")
            rows.append(
                dict(
                    image=str(folder / row["image"]),
                    sha256=row["sha256"],
                    identity=identity,
                    source="synthetic",
                    layout=row["layout"],
                    **label,
                )
            )
    return rows


def build_manifest(reviews, synthetic, previous=None):
    selected = read_real(reviews.resolve())
    real_ids = {canonical(r["identity"]) for r in selected}
    prior = json.loads(previous.read_text(encoding="utf-8-sig")) if previous else {}
    seen = prior.get("real_train", []) + prior.get("synthetic_train", [])
    data = split_real(selected, seen)
    for split in ("train", "validation"):
        key = "synthetic_" + split
        allowed = {r["identity"] for r in prior[key]} if prior else None
        data[key] = read_synthetic(synthetic.resolve(), split, real_ids, allowed)
    check_splits(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reviews", type=Path)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--previous",
        type=Path,
        help="Previous manifest for the original validation exclusions",
    )
    args = parser.parse_args()
    data = build_manifest(args.reviews, args.synthetic, args.previous)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)
    print({split: len(rows) for split, rows in data.items()})
