from __future__ import annotations
import numpy as np


def make_slices(y: np.ndarray, sr: int, start: int, end: int, slice_ms: int) -> list[np.ndarray]:
    seg = y[start:end]
    slice_len = max(1, int(sr * (slice_ms / 1000.0)))
    slices: list[np.ndarray] = []
    for i in range(0, len(seg), slice_len):
        chunk = seg[i : i + slice_len]
        if len(chunk) > 0:
            slices.append(chunk.astype(np.float32))
    return slices


def reorder_slices(slices: list[np.ndarray], strategy: str, rng: np.random.Generator) -> list[np.ndarray]:
    if not slices:
        return slices

    if strategy == "original":
        return slices
    if strategy == "reverse":
        return list(reversed(slices))
    if strategy == "shuffle":
        idx = np.arange(len(slices))
        rng.shuffle(idx)
        return [slices[i] for i in idx]
    if strategy == "stutter":
        out: list[np.ndarray] = []
        stut_idx = int(rng.integers(0, len(slices)))
        reps = int(rng.integers(2, 5))
        for i, s in enumerate(slices):
            out.append(s)
            if i == stut_idx:
                out.extend([s] * (reps - 1))
        return out
    if strategy == "palindrome":
        return slices + list(reversed(slices))

    return slices


def concat_slices(slices: list[np.ndarray]) -> np.ndarray:
    if not slices:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(slices).astype(np.float32)
