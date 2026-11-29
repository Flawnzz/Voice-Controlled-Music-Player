"""
neural.py - DS-CNN and BC-ResNet recognizers for the deployment app.

Exposes the same interface as the classical recognizers used in main.py:
    recognizer.display_name
    recognizer.class_names
    recognizer.confidence_threshold
    recognizer.predict_proba(audio)   # audio: 1-D float32 array at 16 kHz

Checkpoints are the dictionaries saved by the notebook:
    Models/dscnn.pkl      (MFCC input)
    Models/bcresnet.pkl   (log-mel input)
"""

import os

import numpy as np
import librosa

import torch
import torch.nn as nn
import torch.nn.functional as F

# One thread is enough for a ~50k-parameter model and keeps the server responsive.
torch.set_num_threads(1)


# ============================================================
# DS-CNN  (identical to the notebook)
# ============================================================

class DepthwiseSeparableConv(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.depthwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)

        self.pointwise = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu(x)

        return x


class DSCNN(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.block1 = DepthwiseSeparableConv(32, 64, stride=2)
        self.block2 = DepthwiseSeparableConv(64, 128, stride=2)
        self.block3 = DepthwiseSeparableConv(128, 128, stride=2)
        self.block4 = DepthwiseSeparableConv(128, 256, stride=2)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.conv1(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)

        return self.fc(x)


# ============================================================
# BC-ResNet  (identical to the notebook)
# ============================================================

class BCResBlock(nn.Module):

    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        self.transition = in_ch != out_ch

        layers = []
        if self.transition:
            layers += [
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        layers += [
            nn.Conv2d(out_ch, out_ch, (3, 1), stride=(stride, 1),
                      padding=(1, 0), groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        self.f2 = nn.Sequential(*layers)

        self.f1 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, (1, 3), padding=(0, dilation),
                      dilation=(1, dilation), groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        shortcut = x
        x = self.f2(x)
        aux = x
        x = x.mean(dim=2, keepdim=True)
        x = self.f1(x)
        x = x + aux
        if not self.transition:
            x = x + shortcut
        return F.relu(x)


class BCResNet(nn.Module):
    # Input must be [B, 1, 40, T] (exactly 40 frequency bins)

    def __init__(self, num_classes=5, scale=3):
        super().__init__()
        n = [2, 2, 4, 4]
        c = [int(x * scale) for x in (8, 12, 16, 20)]
        s = [1, 2, 2, 1]
        d = [1, 2, 4, 8]

        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )

        blocks, in_ch = [], 16
        for stage in range(4):
            for i in range(n[stage]):
                blocks.append(BCResBlock(
                    in_ch, c[stage],
                    stride=s[stage] if i == 0 else 1,
                    dilation=d[stage],
                ))
                in_ch = c[stage]
        self.blocks = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, (5, 5), padding=(0, 2), groups=in_ch, bias=False),
            nn.Conv2d(in_ch, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(32, num_classes, 1),
        )

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.head(x).flatten(1)


ARCHITECTURES = {
    "DSCNN": DSCNN,
    "BCResNet": BCResNet,
}

# file name (without .pkl) -> name shown in the UI
CHECKPOINTS = {
    "dscnn": "DS-CNN (MFCC)",
    "bcresnet": "BC-ResNet (log-mel)",
}


# ============================================================
# RECOGNIZER
# ============================================================

class NeuralRecognizer:

    def __init__(self, key, display_name, checkpoint):

        self.key = key
        self.display_name = display_name

        self.class_names = list(checkpoint["class_names"])
        self.confidence_threshold = float(checkpoint["conf_threshold"])

        self.pre = checkpoint["preprocessing"]
        self.feature_type = self.pre["feature_type"]
        self.window_length = int(round(self.pre["sample_rate"] * self.pre["duration"]))

        model = ARCHITECTURES[checkpoint["arch"]](**checkpoint["arch_args"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        self.model = model

    def _fit_length(self, audio):
        # Same pad/crop as training; main.py already sends exactly one window.
        if len(audio) < self.window_length:
            return np.pad(audio, (0, self.window_length - len(audio)), mode="constant")
        return audio[:self.window_length]

    def _features(self, audio):
        p = self.pre

        if self.feature_type == "mfcc":
            feat = librosa.feature.mfcc(
                y=audio,
                sr=p["sample_rate"],
                n_mfcc=p["n_mfcc"],
                n_fft=p["n_fft"],
                hop_length=p["hop_length"],
                win_length=p["win_length"],
            )
        else:
            mel = librosa.feature.melspectrogram(
                y=audio,
                sr=p["sample_rate"],
                n_fft=p["n_fft"],
                hop_length=p["hop_length"],
                win_length=p["win_length"],
                n_mels=p["n_mels"],
            )
            feat = np.log(mel + 1e-6)
            feat = (feat - feat.mean()) / (feat.std() + 1e-5)

        return feat.astype(np.float32)

    def predict_proba(self, audio):

        audio = self._fit_length(np.asarray(audio, dtype=np.float32))

        x = torch.from_numpy(self._features(audio))[None, None]

        with torch.no_grad():
            logits = self.model(x)

        return F.softmax(logits, dim=1)[0].numpy()


def load_neural_models(models_dir):
    """
    {key: NeuralRecognizer} for every checkpoint found in models_dir or in
    models_dir/neural. The subfolder keeps classical.load_models (which tries
    to open every *.pkl) from printing "Failed to load" for these files.
    """

    models = {}

    folders = [models_dir, os.path.join(models_dir, "neural")]

    for key, display_name in CHECKPOINTS.items():

        for folder in folders:

            path = os.path.join(folder, key + ".pkl")

            if not os.path.isfile(path):
                continue

            checkpoint = torch.load(path, map_location="cpu", weights_only=True)

            models[key] = NeuralRecognizer(key, display_name, checkpoint)

            break

    return models
