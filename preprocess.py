import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps


SIZE = (128, 64)


def prepare(row, seed=None):
    raw = Path(row["image"]).read_bytes()
    if row.get("sha256") and hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Image changed: " + str(row["image"]))
    with Image.open(io.BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        # Remove the padding we added to the generated plates.
        if row["source"] == "synthetic":
            if im.size != (256, 128):
                raise ValueError("Unexpected synthetic image size")
            im = (
                im.crop((0, 35, 256, 93))
                if row["layout"] == "long"
                else im.crop((0, 1, 256, 127))
            )
        im = im.resize(SIZE, Image.Resampling.BILINEAR)
        a = np.asarray(im).copy()
    # Only training images get random changes.
    if seed is not None:
        rng = np.random.default_rng(seed)
        if rng.random() > 0.2:
            h, w = a.shape[:2]
            corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            center = np.float32([(w - 1) / 2, (h - 1) / 2])
            angle = np.deg2rad(rng.uniform(-3, 3))
            rot = np.float32(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )
            dest = (corners - center) @ rot.T
            dest += rng.uniform(-0.015, 0.015, (4, 2)) * np.array([w, h])
            scale = min(
                (w - 2) / np.ptp(dest, axis=0)[0], (h - 2) / np.ptp(dest, axis=0)[1], 0.99
            )
            dest *= scale
            dest += center - (dest.min(0) + dest.max(0)) / 2
            mat = cv2.getPerspectiveTransform(corners, dest.astype(np.float32))
            a = cv2.warpPerspective(a, mat, (w, h), borderValue=(133, 133, 133))
            a = a.astype(np.float32) * rng.uniform(0.65, 1.2)
            gradient = np.linspace(rng.uniform(0.7, 1), 1, w)[None, :, None]
            a *= gradient
            a += rng.normal(0, rng.uniform(0, 3), a.shape)
            a = np.clip(a, 0, 255).astype(np.uint8)
            if rng.random() < 0.3:
                a = cv2.GaussianBlur(a, (3, 3), rng.uniform(0.25, 0.6))
            if rng.random() < 0.3:
                ok, jpeg = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(a, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))],
                )
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                a = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(a.astype(np.float32).transpose(2, 0, 1).copy()) / 127.5 - 1
