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


def detect_beats(y: np.ndarray, sr: int) -> tuple[float, np.ndarray]:
    """
    Returns (tempo_bpm, beat_samples).
    beat_samples are sample indices for each detected beat.
    """
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    beat_samples = librosa.frames_to_samples(beat_frames)
    beat_samples = np.clip(beat_samples, 0, max(0, len(y) - 1))
    return float(tempo), beat_samples.astype(int)


def suggest_region(
    y: np.ndarray,
    sr: int,
    loop_sec: float,
    rng: np.random.Generator,
    beat_samples: np.ndarray | None = None,
    beats_per_bar: int = 4,
) -> tuple[int, int]:
    """
    Prefer beat-aligned regions if beat_samples provided & valid.
    Otherwise fallback to random time window of loop_sec.
    """
    n = len(y)

    # ---- Beat-aligned path ----
    if beat_samples is not None and len(beat_samples) >= (beats_per_bar * 2):
        # Choose bars length (you can tweak): 1, 2, or 4 bars
        bar_choices = np.array([1, 2, 4], dtype=int)
        bars = int(rng.choice(bar_choices))
        beats_len = bars * beats_per_bar

        # We need a start beat index such that end beat exists
        max_start = len(beat_samples) - beats_len - 1
        if max_start > 0:
            start_beat = int(rng.integers(0, max_start))
            start = int(beat_samples[start_beat])
            end = int(beat_samples[start_beat + beats_len])

            # safety clamp
            start = max(0, min(start, n - 1))
            end = max(start + 1, min(end, n))
            return start, end

    # ---- Fallback: random time window ----
    win = int(loop_sec * sr)
    win = max(1, min(win, n))
    start = int(rng.integers(0, max(1, n - win + 1)))
    end = start + win
    return start, end
