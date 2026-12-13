import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from model import FullPlateOCR, decode
from preprocess import prepare
from split_data import canonical, check_splits, load_manifest


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def read_test(path, data):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    for row in rows:
        row["image"] = str(path.parent / row["path"])
        row["source"] = "real"
    ids = {canonical(r["en"]) for r in rows}
    hashes = {r["sha256"] for r in rows}
    if len(ids) != len(rows) or len(hashes) != len(rows):
        raise ValueError("Repeated identity or image in the test set")
    # Make sure no test plate was used for training or validation.
    check_splits({**data, "test": rows})
    return rows


@torch.inference_mode()
def predict(model, rows):
    model.eval()
    device = next(model.parameters()).device
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        images = torch.stack([prepare(r) for r in batch]).to(device)
        outputs = model(images)
        en = decode(outputs["en"], "en")
        ar = decode(outputs["ar"], "ar")
        yield from zip(en, ar, strict=True)


def evaluate(model, rows):
    if not rows:
        raise ValueError("Empty evaluation set")
    totals = Counter()
    for row, (en, ar) in zip(rows, predict(model, rows), strict=True):
        # Count a plate only if both readings are correct.
        totals["joint_correct"] += en == row["en"] and ar == row["ar"]
        for lang, text in (("en", en), ("ar", ar)):
            truth = row[lang]
            totals[lang + "_correct"] += text == truth
            totals[lang + "_edits"] += distance(truth, text)
            totals[lang + "_chars"] += len(truth)
    n = len(rows)
    result = dict(
        n=n, joint_correct=totals["joint_correct"], exact_joint=totals["joint_correct"] / n
    )
    for lang in ("en", "ar"):
        result["exact_" + lang] = totals[lang + "_correct"] / n
        result["cer_" + lang] = totals[lang + "_edits"] / totals[lang + "_chars"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--test", type=Path, help="Locked test manifest")
    selection.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    data = load_manifest(args.manifest)
    if args.test:
        rows = read_test(args.test, data)
    else:
        rows = data["synthetic_validation" if args.synthetic else "real_validation"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FullPlateOCR()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    print(json.dumps(evaluate(model.to(device), rows), indent=2))
