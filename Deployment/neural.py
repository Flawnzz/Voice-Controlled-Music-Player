"""
neural.py - ONNX Runtime DS-CNN and BC-ResNet recognizers (zero torch/librosa).
"""

import os
import json
import numpy as np
from scipy.signal import stft, get_window
from scipy.fft import dct
import onnxruntime as ort

CHECKPOINTS = {
    "bcresnet": "BC-ResNet (log-mel)",
    "dscnn": "DS-CNN (MFCC)",
    "tcresnet": "TC-ResNet8 (log-mel)",
}


def _hz_to_mel_slaney(frequencies):
    f_min, f_sp = 0.0, 200.0 / 3
    mels = (frequencies - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    if frequencies.ndim:
        log_t = frequencies >= min_log_hz
        mels[log_t] = min_log_mel + np.log(frequencies[log_t] / min_log_hz) / logstep
    elif frequencies >= min_log_hz:
        mels = min_log_mel + np.log(frequencies / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels):
    f_min, f_sp = 0.0, 200.0 / 3
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    if mels.ndim:
        log_t = mels >= min_log_mel
        freqs[log_t] = min_log_hz * np.exp(logstep * (mels[log_t] - min_log_mel))
    elif mels >= min_log_mel:
        freqs = min_log_hz * np.exp(logstep * (mels - min_log_mel))
    return freqs


def build_mel_filterbank(sr, n_fft, n_mels=128, fmin=0.0, fmax=None):
    if fmax is None:
        fmax = float(sr) / 2

    weights = np.zeros((n_mels, int(1 + n_fft // 2)), dtype=np.float32)
    fftfreqs = np.linspace(0, float(sr) / 2, int(1 + n_fft // 2), endpoint=True)

    min_mel = _hz_to_mel_slaney(np.array(fmin))
    max_mel = _hz_to_mel_slaney(np.array(fmax))
    mels = np.linspace(min_mel, max_mel, n_mels + 2)
    mel_f = _mel_to_hz_slaney(mels)

    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)

    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))

    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


def compute_melspectrogram(audio, sr, n_fft, hop_length, win_length, mel_basis):
    win = get_window("hann", win_length, fftbins=True).astype(np.float32)
    if win_length < n_fft:
        pad_left = (n_fft - win_length) // 2
        pad_right = n_fft - win_length - pad_left
        win = np.pad(win, (pad_left, pad_right))

    _, _, Zxx = stft(
        audio,
        fs=sr,
        window=win,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        nfft=n_fft,
        boundary="constant",
        padded=True,
    )
    power_spec = (np.abs(Zxx) * np.sum(win)) ** 2
    return np.dot(mel_basis, power_spec).astype(np.float32)


def compute_mfcc(audio, sr, n_mfcc, n_fft, hop_length, win_length, mel_basis):
    mel = compute_melspectrogram(audio, sr, n_fft, hop_length, win_length, mel_basis)
    log_spec = 10.0 * np.log10(np.maximum(1e-10, mel))
    log_spec = np.maximum(log_spec, log_spec.max() - 80.0)
    return dct(log_spec, axis=0, type=2, norm="ortho")[:n_mfcc].astype(np.float32)


class NeuralRecognizer:

    def __init__(self, key, display_name, onnx_path, meta):
        self.key = key
        self.display_name = display_name

        self.class_names = list(meta["class_names"])
        self.confidence_threshold = float(meta["conf_threshold"])

        self.pre = meta["preprocessing"]
        self.feature_type = self.pre["feature_type"]
        self.window_length = int(round(self.pre["sample_rate"] * self.pre["duration"]))

        n_mels = 128 if self.feature_type == "mfcc" else self.pre["n_mels"]
        self.mel_basis = build_mel_filterbank(
            sr=self.pre["sample_rate"],
            n_fft=self.pre["n_fft"],
            n_mels=n_mels,
        )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def _fit_length(self, audio):
        if len(audio) < self.window_length:
            return np.pad(audio, (0, self.window_length - len(audio)), mode="constant")
        return audio[:self.window_length]

    def _features(self, audio):
        p = self.pre
        if self.feature_type == "mfcc":
            return compute_mfcc(
                audio=audio,
                sr=p["sample_rate"],
                n_mfcc=p["n_mfcc"],
                n_fft=p["n_fft"],
                hop_length=p["hop_length"],
                win_length=p["win_length"],
                mel_basis=self.mel_basis,
            )
        mel = compute_melspectrogram(
            audio=audio,
            sr=p["sample_rate"],
            n_fft=p["n_fft"],
            hop_length=p["hop_length"],
            win_length=p["win_length"],
            mel_basis=self.mel_basis,
        )
        feat = np.log(mel + 1e-6)
        feat = (feat - feat.mean()) / (feat.std() + 1e-5)
        return feat.astype(np.float32)

    def predict_proba(self, audio):
        audio = self._fit_length(np.asarray(audio, dtype=np.float32))
        x = self._features(audio)[None, None]
        logits = self.session.run(None, {self.input_name: x})[0][0]
        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / np.sum(exp_logits)


def load_neural_models(models_dir):
    models = {}
    folders = [models_dir, os.path.join(models_dir, "neural")]

    for key, display_name in CHECKPOINTS.items():
        for folder in folders:
            onnx_path = os.path.join(folder, f"{key}.onnx")
            meta_path = os.path.join(folder, f"{key}.json")
            if not (os.path.isfile(onnx_path) and os.path.isfile(meta_path)):
                continue
            with open(meta_path, "r") as f:
                meta = json.load(f)
            models[key] = NeuralRecognizer(key, display_name, onnx_path, meta)
            break

    return models