from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np

from .config import SamplerConfig
from .analyze import estimate_tempo, detect_onsets, detect_beats, suggest_region
from .chop import make_slices, reorder_slices, concat_slices, apply_swing_to_slices
from .transforms import time_stretch, lowpass, highpass, fade_in_out, normalize_rms
from .score import score_loop, final_score


@dataclass
class Candidate:
    audio: np.ndarray
    sr: int
    params: dict[str, Any]
    scores: dict[str, Any]
    final: float


def generate_candidates(
    y: np.ndarray,
    sr: int,
    cfg: SamplerConfig,
    seed: int = 0,
) -> tuple[dict[str, Any], list[Candidate]]:
    rng = np.random.default_rng(seed)

    tempo_bpm, beat_samples = detect_beats(y, sr)

    analysis = {
        "tempo_bpm": tempo_bpm,
        "beats_samples": beat_samples.tolist(),
        "onsets_samples": detect_onsets(y, sr).tolist(),
        "duration_sec": float(len(y) / sr),
    }

    cands: list[Candidate] = []

    for _ in range(cfg.n_generate):
        loop_sec = float(rng.uniform(cfg.loop_sec_min, cfg.loop_sec_max))
        start, end = suggest_region(y, sr, loop_sec=loop_sec, rng=rng, beat_samples=beat_samples, beats_per_bar=4)

        slice_ms = int(rng.choice(cfg.slice_ms_choices))
        strategy = str(rng.choice(cfg.reorder_strategies))

        slices = make_slices(y, sr, start, end, slice_ms=slice_ms)
        slices2 = reorder_slices(slices, strategy=strategy, rng=rng)

        # Swing (probabilistic)
        use_swing = rng.random() < cfg.swing_apply_prob
        swing_amt = float(rng.uniform(cfg.swing_min, cfg.swing_max)) if use_swing else 0.0
        slices2 = apply_swing_to_slices(slices2, sr, swing=swing_amt)

        loop = concat_slices(slices2)

        # time-stretch
        rate = float(rng.uniform(cfg.stretch_min, cfg.stretch_max))
        loop = time_stretch(loop, rate=rate)

        # filter
        ftype = str(rng.choice(cfg.filter_types))
        cutoff = None
        if ftype == "lowpass":
            cutoff = float(rng.uniform(cfg.lowpass_cutoff_min, cfg.lowpass_cutoff_max))
            loop = lowpass(loop, sr, cutoff_hz=cutoff)
        elif ftype == "highpass":
            cutoff = float(rng.uniform(cfg.highpass_cutoff_min, cfg.highpass_cutoff_max))
            loop = highpass(loop, sr, cutoff_hz=cutoff)

        # finish
        loop = normalize_rms(loop, target_rms=cfg.target_rms)
        loop = fade_in_out(loop, sr, ms=cfg.fade_ms)

        scores = score_loop(loop, sr)
        fin = final_score(scores)

        # gating
        if scores["rms"] < cfg.min_rms:
            continue
        if scores["silence_ratio"] > cfg.max_silence_ratio:
            continue

        params = {
            "region_start": int(start),
            "region_end": int(end),
            "loop_sec": loop_sec,
            "slice_ms": slice_ms,
            "reorder": strategy,
            "stretch_rate": rate,
            "filter_type": ftype,
            "filter_cutoff": cutoff,
            "swing": swing_amt,
        }

        cands.append(Candidate(audio=loop, sr=sr, params=params, scores=scores, final=fin))

    cands.sort(key=lambda c: c.final, reverse=True)
    return analysis, cands[: cfg.n_keep]
