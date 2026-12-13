import re

import torch
from torch import nn
from torch.nn import functional as F

EN = "0123456789ABDEGHJKLNRSTUVXZ"
MAPPING = dict(zip("ABDEGHJKLNRSTUVXZ", "ابدعقهحكلنرسطوىصم"))
AR = "٠١٢٣٤٥٦٧٨٩" + "".join(MAPPING.values())
ALPHABETS = {"en": EN, "ar": AR}

BLANK = len(EN)


def basic_block(inputs, outputs):
    middle = outputs // 4
    return nn.Sequential(
        nn.Conv2d(inputs, middle, 1),
        nn.ReLU(),
        nn.Conv2d(middle, middle, (3, 1), padding=(1, 0)),
        nn.ReLU(),
        nn.Conv2d(middle, middle, (1, 3), padding=(0, 1)),
        nn.ReLU(),
        nn.Conv2d(middle, outputs, 1),
    )


# Backbone based on https://github.com/sirius-ai/LPRNet_Pytorch
class LPRNet(nn.Module):
    def __init__(self, classes=BLANK + 1, dropout=0.5):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), stride=(1, 1, 1)),
            basic_block(64, 128),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), stride=(2, 1, 2)),
            basic_block(64, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            basic_block(256, 256),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), stride=(4, 1, 2)),
            nn.Dropout(dropout),
            nn.Conv2d(64, 256, (1, 4)),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(256, classes, (13, 1)),
            nn.BatchNorm2d(classes),
            nn.ReLU(),
        )
        self.fusion = nn.Conv2d(448 + classes, classes, 1)


class FullPlateOCR(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        # Both languages use the same image features.
        self.backbone = LPRNet(dropout=dropout).backbone[:20]
        self.classifiers = nn.ModuleDict(
            {
                lang: nn.Sequential(
                    nn.Conv2d(256, 28, (13, 1)), nn.BatchNorm2d(28), nn.ReLU()
                )
                for lang in ALPHABETS
            }
        )
        self.fusions = nn.ModuleDict({lang: nn.Conv2d(476, 28, 1) for lang in ALPHABETS})

    def forward(self, x):
        features = []
        for index, layer in enumerate(self.backbone):
            x = layer(x)
            if index in (2, 6, 13):
                features.append(x)

        result = {}
        for lang in ("ar", "en"):
            shared = F.adaptive_avg_pool2d(x, (16, x.shape[-1]))
            last = self.classifiers[lang](shared)
            context = [F.adaptive_avg_pool2d(f, last.shape[-2:]) for f in features] + [last]
            context = [
                f / f.square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-6)
                for f in context
            ]
            result[lang] = self.fusions[lang](torch.cat(context, dim=1)).mean(2)
        return result


def targets(identity):
    if not re.fullmatch(r"[0-9]{1,4}[ABDEGHJKLNRSTUVXZ]{1,3}", identity):
        raise ValueError(identity)
    return {
        "en": identity,
        "ar": "".join(chr(0x660 + int(c)) if c.isdigit() else MAPPING[c] for c in identity),
    }


def loss(outputs, labels, languages=("en", "ar")):
    losses = []
    for lang in languages:
        logits = outputs[lang]
        texts = [t[lang] for t in labels]
        steps = logits.shape[-1]
        # CTC needs a blank between repeated characters.
        for t in texts:
            if len(t) + sum(a == b for a, b in zip(t, t[1:])) > steps:
                raise ValueError("CTC time dimension too short")
        encoded = torch.tensor(
            [ALPHABETS[lang].index(c) for t in texts for c in t], dtype=torch.long
        )
        value = F.ctc_loss(
            logits.float().log_softmax(1).permute(2, 0, 1),
            encoded,
            torch.full((len(texts),), steps, dtype=torch.long),
            torch.tensor(list(map(len, texts))),
            blank=BLANK,
            zero_infinity=False,
        )
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite CTC loss")
        losses.append(value)
    return torch.stack(losses).mean()


def decode(logits, lang):
    predictions = []
    for seq in logits.argmax(1).detach().cpu().tolist():
        previous = None
        chars = []
        for value in seq:
            if value != BLANK and value != previous:
                chars.append(ALPHABETS[lang][value])
            previous = value
        predictions.append("".join(chars))
    return predictions
