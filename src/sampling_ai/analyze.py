from __future__ import annotations
import numpy as np
import librosa


def estimate_tempo(y: np.ndarray, sr: int) -> float:
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(tempo)


def detect_onsets(y: np.ndarray, sr: int) -> np.ndarray:
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units="frames")
    onset_samples = librosa.frames_to_samples(onset_frames)
    onset_samples = np.clip(onset_samples, 0, max(0, len(y) - 1))
    return onset_samples.astype(int)


def suggest_region(
    y: np.ndarray,
    sr: int,
    loop_sec: float,
    rng: np.random.Generator
) -> tuple[int, int]:
    """Pick a random contiguous region of loop_sec length."""
    n = len(y)
    win = int(loop_sec * sr)
    win = max(1, min(win, n))
    start = int(rng.integers(0, max(1, n - win + 1)))
    end = start + win
    return start, end
