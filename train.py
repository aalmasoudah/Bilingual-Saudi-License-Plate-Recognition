import argparse
import json
import math
import random
from itertools import count
from pathlib import Path

import torch

from evaluate import evaluate
from model import FullPlateOCR, loss
from preprocess import prepare
from split_data import SEED, load_manifest

REAL_BATCH = 4
SYNTHETIC_BATCH = 12


def batches(data, epoch):
    real = data["real_train"]
    synthetic = data["synthetic_train"]
    rng = random.Random(SEED + epoch)
    real_order = rng.sample(range(len(real)), len(real))
    syn_order = rng.sample(range(len(synthetic)), len(synthetic))
    needed = math.ceil(len(synthetic) / SYNTHETIC_BATCH) * REAL_BATCH
    # Shuffle the real images again when we run out.
    while len(real_order) < needed:
        real_order.extend(rng.sample(range(len(real)), len(real)))

    for step, start in enumerate(range(0, len(synthetic), SYNTHETIC_BATCH)):
        offset = step * REAL_BATCH
        real_batch = [real[i] for i in real_order[offset : offset + REAL_BATCH]]
        syn_batch = [synthetic[i] for i in syn_order[start : start + SYNTHETIC_BATCH]]
        seed = SEED + epoch * 1000003 + step * (REAL_BATCH + SYNTHETIC_BATCH)
        images = torch.stack(
            [prepare(row, seed + i) for i, row in enumerate(real_batch + syn_batch)]
        )
        yield images, real_batch, syn_batch


def train_epoch(model, data, epoch, optimizer, device):
    model.train()
    for images, real, synthetic in batches(data, epoch):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images.to(device))
        n = len(real)
        real_outputs = {k: v[:n] for k, v in outputs.items()}
        syn_outputs = {k: v[n:] for k, v in outputs.items()}

        real_en = loss(real_outputs, real, ("en",))
        real_ar = loss(real_outputs, real, ("ar",))
        syn_both = loss(syn_outputs, synthetic)
        # Give real and synthetic images equal weight.
        total = 0.25 * real_en + 0.25 * real_ar + 0.5 * syn_both

        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()


def score(metrics):
    mean_cer = (metrics["cer_ar"] + metrics["cer_en"]) / 2
    # If accuracy is tied, pick the lower error rate.
    return metrics["exact_joint"], -mean_cer


def train(manifest, output, epochs=None):
    data = load_manifest(manifest)
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    model = FullPlateOCR().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )

    synthetic = data["synthetic_validation"]
    monitor = random.Random(SEED).sample(synthetic, min(1000, len(synthetic)))
    best = score(evaluate(model, data["real_validation"]))
    checkpoint = output / "best.pt"
    torch.save({"model": model.state_dict(), "epoch": 0}, checkpoint)
    stale = 0
    history = []

    for epoch in count(1):
        train_epoch(model, data, epoch, optimizer, device)
        real_metrics = evaluate(model, data["real_validation"])
        syn_metrics = evaluate(model, monitor)
        current = score(real_metrics)
        stale = 0 if current[0] > best[0] else stale + 1
        if current > best:
            best = current
            torch.save({"model": model.state_dict(), "epoch": epoch}, checkpoint)

        scheduler.step(real_metrics["exact_joint"])
        history.append(
            dict(
                epoch=epoch,
                real_validation=real_metrics,
                synthetic_monitor=syn_metrics,
                lr=optimizer.param_groups[0]["lr"],
            )
        )
        (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Epoch {epoch}   Joint accuracy {current[0]:.2%}", flush=True)
        if epoch >= 10 and stale >= 8:
            break
        if epochs is not None and epoch >= epochs:
            break

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    results = dict(
        best_epoch=saved["epoch"],
        real_validation=evaluate(model, data["real_validation"]),
        synthetic_validation=evaluate(model, synthetic),
    )
    (output / "final_evaluation.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="New training directory")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("epochs must be positive")
    train(args.manifest, args.output, args.epochs)
