from __future__ import annotations
import numpy as np
import librosa
from scipy.signal import butter, filtfilt


def time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
    rate = float(rate)
    rate = max(0.25, min(rate, 4.0))
    if len(y) < 32:
        return y.astype(np.float32)
    return librosa.effects.time_stretch(y.astype(np.float32), rate=rate).astype(np.float32)


def _butter_filter(y: np.ndarray, sr: int, cutoff_hz: float, btype: str, order: int = 4) -> np.ndarray:
    cutoff_hz = float(cutoff_hz)
    nyq = 0.5 * sr
    cutoff = max(1.0, min(cutoff_hz, nyq - 1.0)) / nyq
    b, a = butter(order, cutoff, btype=btype)
    return filtfilt(b, a, y.astype(np.float32)).astype(np.float32)


def lowpass(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    return _butter_filter(y, sr, cutoff_hz, btype="low")


def highpass(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    return _butter_filter(y, sr, cutoff_hz, btype="high")


def fade_in_out(y: np.ndarray, sr: int, ms: int = 10) -> np.ndarray:
    y = y.astype(np.float32)
    n = len(y)
    if n < 2:
        return y

    fade = int(sr * (ms / 1000.0))
    fade = max(1, min(fade, n // 2))

    w_in = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    w_out = np.linspace(1.0, 0.0, fade, dtype=np.float32)

    out = y.copy()
    out[:fade] *= w_in
    out[-fade:] *= w_out
    return out


def normalize_rms(y: np.ndarray, target_rms: float = 0.10) -> np.ndarray:
    y = y.astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(y))) + 1e-9)
    gain = float(target_rms / rms)
    gain = max(0.1, min(gain, 10.0))
    out = y * gain
    # soft clip to avoid harsh digital clipping
    out = np.tanh(out).astype(np.float32)
    return out
