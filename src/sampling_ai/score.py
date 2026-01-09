from __future__ import annotations
import numpy as np
import librosa


def rms_energy(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y))) + 1e-9)


def silence_ratio(y: np.ndarray, threshold_db: float = -45.0) -> float:
    thr = 10.0 ** (threshold_db / 20.0)
    if len(y) == 0:
        return 1.0
    return float(np.mean(np.abs(y) < thr))


def spectral_centroid(y: np.ndarray, sr: int) -> float:
    if len(y) < 2048:
        return 0.0
    sc = librosa.feature.spectral_centroid(y=y, sr=sr)
    return float(np.mean(sc))


def onset_density(y: np.ndarray, sr: int) -> float:
    if len(y) < 2048:
        return 0.0
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    dur = max(1e-6, len(y) / sr)
    return float(len(onsets) / dur)


def loopability_score(y: np.ndarray, sr: int) -> float:
    n = len(y)
    k = int(sr * 0.10)  # 100ms
    if n < 2 * k or k < 8:
        return 0.0
    a = y[:k].astype(np.float32)
    b = y[-k:].astype(np.float32)
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    corr = float(np.dot(a, b) / denom)
    return float((corr + 1.0) * 0.5)  # [-1,1] -> [0,1]


def score_loop(y: np.ndarray, sr: int) -> dict:
    return {
        "rms": rms_energy(y),
        "silence_ratio": silence_ratio(y),
        "spectral_centroid": spectral_centroid(y, sr),
        "onset_density": onset_density(y, sr),
        "loopability": loopability_score(y, sr),
    }


def final_score(scores: dict) -> float:
    s = 0.0
    s += 1.6 * float(scores.get("loopability", 0.0))
    s += 0.6 * min(float(scores.get("onset_density", 0.0)) / 6.0, 1.0)
    s += 0.4 * min(float(scores.get("rms", 0.0)) / 0.15, 1.0)
    s -= 1.2 * min(float(scores.get("silence_ratio", 1.0)), 1.0)
    return float(s)
