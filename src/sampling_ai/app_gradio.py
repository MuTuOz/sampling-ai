from __future__ import annotations
from pathlib import Path
import gradio as gr

from .config import SamplerConfig
from .io_audio import load_audio
from .search import generate_candidates
from .render import make_session_dir, export_candidate


def run_pipeline(audio_path: str, n_generate: int, n_keep: int, seed: int):
    cfg = SamplerConfig(n_generate=int(n_generate), n_keep=int(n_keep))

    y, sr = load_audio(audio_path, sr=cfg.sr)
    analysis, cands = generate_candidates(y, sr, cfg, seed=int(seed))

    session_dir = make_session_dir("outputs")

    items = []
    for i, c in enumerate(cands, start=1):
        meta = {
            "analysis": analysis,
            "params": c.params,
            "scores": c.scores,
            "final_score": c.final,
        }
        wav_path, json_path = export_candidate(session_dir, i, c.audio, c.sr, meta)

        label = (
            f"#{i:02d}  score={c.final:.3f}  "
            f"slice={c.params['slice_ms']}ms  "
            f"reorder={c.params['reorder']}  "
            f"stretch={c.params['stretch_rate']:.2f}  "
            f"filter={c.params['filter_type']}"
        )
        items.append((label, str(wav_path), str(json_path)))

    # Gradio expects a list of (name, audio_path) for Gallery-like patterns;
    # We'll show audio players plus JSON download links as text.
    audio_outputs = [(name, audio) for (name, audio, _json) in items]
    json_outputs = "\n".join([f"{name}  ->  {jsonp}" for (name, _a, jsonp) in items])

    return audio_outputs, f"Session saved to: {session_dir}", json_outputs


def build_app():
    with gr.Blocks(title="Sampling AI MVP") as demo:
        gr.Markdown("# Sampling AI — AI-assisted sampling exploration (MVP)")
        gr.Markdown("Upload an audio file, generate candidate chopped/transformed loops, then download the WAVs from the output folder.")

        with gr.Row():
            audio_in = gr.Audio(type="filepath", label="Input audio (WAV recommended; MP3 may require ffmpeg)")
        with gr.Row():
            n_generate = gr.Slider(10, 300, value=60, step=10, label="Candidates to generate")
            n_keep = gr.Slider(4, 60, value=24, step=1, label="Keep top N")
            seed = gr.Number(value=0, precision=0, label="Random seed")

        btn = gr.Button("Generate loops")

        out_gallery = gr.Gallery(label="Results (name + playable audio)", columns=1, rows=8, height=520)
        out_status = gr.Textbox(label="Status")
        out_json = gr.Textbox(label="JSON metadata paths (also in outputs folder)", lines=8)

        btn.click(
            fn=run_pipeline,
            inputs=[audio_in, n_generate, n_keep, seed],
            outputs=[out_gallery, out_status, out_json],
        )

    return demo


if __name__ == "__main__":
    build_app().launch(inbrowser=True, show_error=True)
