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

def _param_distance(a_params: dict, b_params: dict) -> float:
    """
    0.0 = çok benzer, 1.0 = çok farklı
    Basit bir metrik: kategorik farklar + sayısal farklar.
    """
    # kategorikler
    cat_keys = ["reorder", "filter_type", "slice_ms"]
    cat_diff = 0.0
    for k in cat_keys:
        cat_diff += 1.0 if a_params.get(k) != b_params.get(k) else 0.0
    cat_diff /= len(cat_keys)  # 0..1

    # sayısallar
    # stretch_rate: genelde 0.8..1.25 arası
    ar = float(a_params.get("stretch_rate", 1.0))
    br = float(b_params.get("stretch_rate", 1.0))
    stretch_diff = min(abs(ar - br) / 0.45, 1.0)  # 0..1

    # cutoff (varsa): farklı filter tiplerinde cutoff anlamsız olabilir, o yüzden sadece ikisi de aynı tipteyse bak
    ac = a_params.get("filter_cutoff", None)
    bc = b_params.get("filter_cutoff", None)
    if ac is None or bc is None or a_params.get("filter_type") != b_params.get("filter_type"):
        cutoff_diff = 0.0
    else:
        ac = float(ac); bc = float(bc)
        # kaba normalize (0..1)
        cutoff_diff = min(abs(ac - bc) / 6000.0, 1.0)

    # swing varsa katkı
    asw = float(a_params.get("swing", 0.0))
    bsw = float(b_params.get("swing", 0.0))
    swing_diff = min(abs(asw - bsw) / 0.30, 1.0)

    # ağırlıklar (en çok karakteri belirleyen: reorder/slice/filter)
    dist = (
        0.55 * cat_diff +
        0.20 * stretch_diff +
        0.15 * cutoff_diff +
        0.10 * swing_diff
    )
    return float(max(0.0, min(dist, 1.0)))


def _select_diverse(cands: list["Candidate"], k: int, min_dist: float, max_tries: int) -> list["Candidate"]:
    """
    Greedy diverse selection:
    - en yüksek skordan başla
    - her yeni adayı seçilmişlerle kıyasla
    - hepsinden uzaklığı min_dist üstündeyse kabul
    """
    if not cands:
        return []

    selected: list[Candidate] = []
    tries = 0

    for cand in cands:
        if len(selected) >= k:
            break
        if tries >= max_tries:
            break
        tries += 1

        ok = True
        for s in selected:
            d = _param_distance(cand.params, s.params)
            if d < min_dist:
                ok = False
                break
        if ok:
            selected.append(cand)

    # Eğer çok az seçildiyse, kalanları skor sırasıyla doldur (fallback)
    if len(selected) < k:
        selected_ids = set(id(c) for c in selected)
        for cand in cands:
            if len(selected) >= k:
                break
            if id(cand) not in selected_ids:
                selected.append(cand)

    return selected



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
    if cfg.diversity_enabled:
        max_tries = int(cfg.n_keep * cfg.diversity_max_tries_factor)
        chosen = _select_diverse(cands, cfg.n_keep, min_dist=cfg.diversity_min_distance, max_tries=max_tries)
    else:
        chosen = cands[: cfg.n_keep]
    return analysis, chosen

