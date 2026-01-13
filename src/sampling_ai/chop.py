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

def apply_swing_to_slices(
    slices: list[np.ndarray],
    sr: int,
    swing: float,
    min_shift_ms: float = 2.0,
    max_shift_ms: float = 25.0,
) -> list[np.ndarray]:
    """
    Slice-based swing:
    - even index slices: slightly 'advance' (cut start, pad end)
    - odd index slices: slightly 'delay'   (pad start, cut end)
    This keeps overall length constant.
    swing: 0.0..0.45 (fraction-ish), we map it to a shift amount per slice.
    """
    if not slices or swing <= 0.0:
        return slices

    out: list[np.ndarray] = []

    for i, s in enumerate(slices):
        s = s.astype(np.float32)
        n = len(s)
        if n < 16:
            out.append(s)
            continue

        # shift amount based on slice length + clamp to sensible ms range
        shift = int(n * float(swing))
        shift_min = int(sr * (min_shift_ms / 1000.0))
        shift_max = int(sr * (max_shift_ms / 1000.0))
        shift = max(shift_min, min(shift, shift_max))
        shift = min(shift, n - 8)  # safety

        if shift <= 0:
            out.append(s)
            continue

        if i % 2 == 0:
            # "advance" slice: remove a bit from start, pad same amount at end
            new_s = np.concatenate([s[shift:], np.zeros(shift, dtype=np.float32)])
        else:
            # "delay" slice: pad at start, remove same amount from end
            new_s = np.concatenate([np.zeros(shift, dtype=np.float32), s[:-shift]])

        out.append(new_s.astype(np.float32))

    return out

