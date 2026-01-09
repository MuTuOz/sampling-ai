from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .io_audio import save_wav


def make_session_dir(base: str = "outputs") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session = Path(base) / f"session_{ts}"
    session.mkdir(parents=True, exist_ok=True)
    return session


def export_candidate(
    session_dir: Path,
    idx: int,
    audio,
    sr: int,
    meta: dict[str, Any],
) -> tuple[Path, Path]:
    wav_path = session_dir / f"loop_{idx:04d}.wav"
    json_path = session_dir / f"loop_{idx:04d}.json"
    save_wav(str(wav_path), audio, sr)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return wav_path, json_path
