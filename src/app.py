"""Serve the pretrained Whisper models in a local Gradio interface."""

import logging
import math
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import gradio as gr
import soundfile as sf

from .transcription import MODELS, choose_device, load_model, transcribe_file


LOGGER = logging.getLogger(__name__)
UPLOAD_FORMATS = {".wav", ".mp3", ".flac"}
APP_CSS = """
.gradio-container { max-width: 1400px !important; margin: 0 auto; }
#speech-intro { margin: 1.5rem 0 1rem; }
#speech-intro h1 { font-size: clamp(2rem, 5vw, 3rem); letter-spacing: -.04em; }
#primary-text textarea, #comparison-text textarea, .speech-metric input {
    color: var(--body-text-color);
    -webkit-text-fill-color: var(--body-text-color);
    opacity: 1;
}
"""


class TranscriptionError(Exception):
    """An actionable error message that can be shown in the browser."""


@dataclass(frozen=True)
class Transcript:
    model: str
    text: str
    elapsed_s: float


def audio_duration(audio_path: Path) -> float:
    """Validate supported audio and read its duration from the file metadata."""
    if audio_path.suffix.lower() not in UPLOAD_FORMATS:
        raise TranscriptionError("Upload a WAV, MP3, or FLAC file.")
    if not audio_path.is_file():
        raise TranscriptionError("The audio file is unavailable. Record or upload it again.")
    try:
        duration_s = sf.info(audio_path).duration
    except (OSError, RuntimeError) as error:
        raise TranscriptionError("This audio file could not be read. Try a new recording or export the file again.") from error
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise TranscriptionError("The audio is empty. Record or upload a clip with sound.")
    return duration_s


def create_transcriber(device: str) -> Callable[[str | None, str, bool], tuple[float, list[Transcript]]]:
    """Reuse one lazily loaded copy of each model for the app's inference queue."""

    @cache
    def get_model(model_name: str):
        return load_model(model_name, device)

    def transcribe(audio_file: str | None, model_name: str, compare: bool) -> tuple[float, list[Transcript]]:
        if not audio_file:
            raise TranscriptionError("Record or upload audio first.")
        if model_name not in MODELS:
            raise TranscriptionError("Choose tiny.en or base.en.")
        audio_path = Path(audio_file)
        duration_s = audio_duration(audio_path)
        if not shutil.which("ffmpeg"):
            raise TranscriptionError("Install FFmpeg and add it to PATH, then restart the app.")

        model_names = tuple(MODELS) if compare else (model_name,)
        transcripts = []
        for name in model_names:
            try:
                model = get_model(name)
            except (OSError, RuntimeError, ValueError) as error:
                LOGGER.exception("Could not load Whisper %s", name)
                raise TranscriptionError(
                    f"Could not load {name}. Check your connection for the first download and try again."
                ) from error
            try:
                text, elapsed_s = transcribe_file(model, audio_path, device)
            except (OSError, RuntimeError, ValueError) as error:
                LOGGER.exception("Whisper %s could not transcribe the audio", name)
                raise TranscriptionError(
                    f"{name} could not transcribe this audio. Try a shorter clip or export it again."
                ) from error
            transcripts.append(Transcript(name, text, elapsed_s))
        return duration_s, transcripts

    return transcribe


def write_download(directory: Path, transcripts: list[Transcript]) -> Path:
    """Write a UTF-8 download with an independent path for each request."""
    request_dir = Path(mkdtemp(dir=directory))
    if len(transcripts) == 1:
        transcript = transcripts[0]
        destination = request_dir / f"transcript-{transcript.model}.txt"
        contents = transcript.text
    else:
        destination = request_dir / "transcript-comparison.txt"
        contents = "\n\n".join(f"{item.model}\n{item.text}" for item in transcripts)
    destination.write_text(contents + "\n", encoding="utf-8")
    return destination


def create_app(download_dir: Path) -> gr.Blocks:
    """Build the user interface around the existing local transcription functions."""
    device = choose_device()
    transcribe = create_transcriber(device)

    def run(audio_file: str | None, model_name: str, compare: bool) -> tuple:
        try:
            duration_s, transcripts = transcribe(audio_file, model_name, compare)
        except TranscriptionError as error:
            return (
                gr.update(value="", label="Transcript"), None,
                gr.update(visible=False), "", None, None,
                gr.update(value=None, interactive=False), f"**Error** · {error}",
            )

        primary = transcripts[0]
        secondary = transcripts[1] if compare else None
        empty = [item.model for item in transcripts if not item.text]
        message = f"No speech text was produced by {', '.join(empty)}." if empty else ""
        download = None
        if len(empty) != len(transcripts):
            try:
                download = str(write_download(download_dir, transcripts))
            except OSError:
                LOGGER.exception("Could not prepare the transcription download")
                message = (message + " The TXT file could not be saved. You can still copy the transcript.").strip()

        return (
            gr.update(value=primary.text, label=f"{primary.model} transcript"),
            primary.elapsed_s,
            gr.update(visible=secondary is not None),
            secondary.text if secondary else "",
            secondary.elapsed_s if secondary else None,
            duration_s,
            gr.update(value=download, interactive=download is not None),
            message,
        )

    with gr.Blocks(title="Speech to Text", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        gr.Markdown(
            "# Speech to Text\nRecord or upload English audio and save the Whisper transcript as a TXT file.",
            elem_id="speech-intro",
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                audio = gr.Audio(
                    sources=["upload", "microphone"], type="filepath", label="Audio input",
                    buttons=[], elem_id="speech-audio",
                )
                gr.Markdown("Upload WAV, MP3, or FLAC, or use **Record audio** with your microphone.")
                model = gr.Radio(list(MODELS), value="tiny.en", label="Whisper model")
                compare = gr.Checkbox(label="Compare both models")
                submit = gr.Button("Transcribe", variant="primary")
                gr.Markdown(f"Inference device · {device.upper()}")
            with gr.Column(scale=2, min_width=300):
                duration = gr.Number(
                    label="Audio duration (seconds)", precision=2, interactive=False, elem_classes="speech-metric",
                )
                with gr.Row():
                    with gr.Column(min_width=230):
                        primary_text = gr.Textbox(label="Transcript", lines=9, interactive=False, elem_id="primary-text")
                        primary_time = gr.Number(
                            label="Inference time (seconds)", precision=3, interactive=False, elem_classes="speech-metric",
                        )
                    with gr.Column(visible=False, min_width=230) as comparison_output:
                        secondary_text = gr.Textbox(label="base.en transcript", lines=9, interactive=False, elem_id="comparison-text")
                        secondary_time = gr.Number(
                            label="Inference time (seconds)", precision=3, interactive=False, elem_classes="speech-metric",
                        )
                download_button = gr.DownloadButton("Download TXT", interactive=False)
                status = gr.Markdown()

        compare.change(
            lambda enabled: gr.update(interactive=not enabled), compare, model,
            queue=False, api_visibility="private",
        )
        submit.click(
            run,
            inputs=[audio, model, compare],
            outputs=[
                primary_text, primary_time, comparison_output, secondary_text,
                secondary_time, duration, download_button, status,
            ],
            api_name="transcribe",
            concurrency_limit=1,
        )
    return demo.queue()


def main() -> None:
    with TemporaryDirectory(prefix="whisper-transcripts-") as directory:
        demo = create_app(Path(directory))
        try:
            demo.launch(
                server_name="127.0.0.1", share=False, css=APP_CSS,
                theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"]),
            )
        finally:
            demo.close()


if __name__ == "__main__":
    main()
