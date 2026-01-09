from __future__ import annotations
import numpy as np
import librosa
import soundfile as sf


def ensure_mono(y: np.ndarray) -> np.ndarray:
    if y.ndim == 1:
        return y
    # (channels, samples) or (samples, channels)
    if y.shape[0] <= 2 and y.shape[0] < y.shape[1]:
        return np.mean(y, axis=0)
    return np.mean(y, axis=1)


def load_audio(path: str, sr: int) -> tuple[np.ndarray, int]:
    # librosa handles resampling + many formats; MP3 may require ffmpeg installed.
    y, _loaded_sr = librosa.load(path, sr=sr, mono=False)
    y = ensure_mono(y).astype(np.float32)
    return y, sr


def save_wav(path: str, y: np.ndarray, sr: int) -> None:
    y = np.asarray(y, dtype=np.float32)
    sf.write(path, y, sr, subtype="PCM_16")
