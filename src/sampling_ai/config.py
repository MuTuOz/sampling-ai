from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SamplerConfig:
    sr: int = 44100

    # Swing (0.0 = düz, 0.30 civarı belirgin swing)
    swing_min: float = 0.00
    swing_max: float = 0.28
    swing_apply_prob: float = 0.70  # her candidate'a uygulama ihtimali


    # How many candidates to try, and how many to keep (ranked)
    n_generate: int = 60
    n_keep: int = 24

    # Loop duration bounds (seconds)
    loop_sec_min: float = 2.0
    loop_sec_max: float = 6.0

    # Chop sizes (milliseconds)
    slice_ms_choices: Sequence[int] = (80, 120, 200, 400)

    # Reorder strategies
    reorder_strategies: Sequence[str] = (
        "original",
        "reverse",
        "shuffle",
        "stutter",
        "palindrome",
    )

    # Time-stretch rates
    stretch_min: float = 0.80
    stretch_max: float = 1.25

    # Filter settings
    filter_types: Sequence[str] = ("none", "lowpass", "highpass")
    lowpass_cutoff_min: float = 800.0
    lowpass_cutoff_max: float = 6000.0
    highpass_cutoff_min: float = 40.0
    highpass_cutoff_max: float = 600.0

    # Simple quality gates
    min_rms: float = 0.02
    max_silence_ratio: float = 0.40

    # Finishing touches
    fade_ms: int = 10
    target_rms: float = 0.10

    # Diversity filtering
    diversity_enabled: bool = True
    diversity_min_distance: float = 0.55  # 0..1 arası gibi (yüksek = daha farklı)
    diversity_max_tries_factor: int = 6   # n*6 candidate'a bakıp seçmeye çalış

