"""Run pretrained Whisper inference and the local command-line benchmark."""

import argparse
import gc
import platform
import shutil
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
import torch
import whisper
from tqdm.auto import tqdm

from .dataset import Sample, index_recordings, prepare_dataset, select_samples
from .evaluation import build_submission_zip, format_summary, write_report, write_results
from .visualization import save_figures


MODELS = {"tiny.en": 39, "base.en": 74}  # Approximate parameter counts in millions.
DECODING = {
    "language": "en",
    "task": "transcribe",
    "temperature": 0.0,
    "beam_size": 1,
    "condition_on_previous_text": False,
    "verbose": None,
}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac"}


def choose_device() -> str:
    """Use CUDA when PyTorch can access it."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def runtime_description(device: str) -> str:
    """Describe the hardware and software used for timing."""
    hardware = torch.cuda.get_device_name() if device == "cuda" else platform.processor() or platform.machine()
    precision = "FP16" if device == "cuda" else "FP32"
    if device == "cpu":
        hardware += f", {torch.get_num_threads()} PyTorch threads"
    return (
        f"{device.upper()} ({hardware}, {precision}), {platform.system()}, "
        f"Python {platform.python_version()}, PyTorch {torch.__version__}, Whisper {version('openai-whisper')}"
    )


def load_model(model_name: str, device: str) -> Any:
    """Load an English Whisper checkpoint using the default on-disk cache."""
    if model_name not in MODELS:
        raise ValueError(f"Choose one of {', '.join(MODELS)}.")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg must be installed and available on PATH.")
    return whisper.load_model(model_name, device=device).eval()


def transcribe_file(model: Any, audio_path: Path, device: str) -> tuple[str, float]:
    """Measure wall-clock transcription, including file decoding and CUDA completion."""
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio format: {audio_path.suffix}")
    if device == "cuda":
        torch.cuda.synchronize()
    started = perf_counter()
    with torch.inference_mode():
        result = model.transcribe(str(audio_path), fp16=device == "cuda", **DECODING)
    if device == "cuda":
        torch.cuda.synchronize()
    return result["text"].strip(), perf_counter() - started


def run_benchmark(
    samples: Sequence[Sample],
    device: str,
    preview_callback: Callable[[dict], None] | None = None,
) -> pd.DataFrame:
    """Warm up each model on one clip, then time the same complete sample list."""
    if not samples:
        raise ValueError("Select at least one recording.")
    rows = []
    for model_name in MODELS:
        print(f"Loading Whisper {model_name} on {device.upper()}")
        model = load_model(model_name, device)
        try:
            preview = transcribe_sample(model, model_name, samples[0], device)
            if preview_callback is not None:
                preview_callback(preview)
            if preview["error"]:
                print(f"Warm-up failed for {model_name} on {preview['audio_id']}. It will be retried in the batch.")
            for sample in tqdm(samples, desc=f"Whisper {model_name}", unit="clip"):
                rows.append(transcribe_sample(model, model_name, sample, device))
        finally:
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def transcribe_sample(model: Any, model_name: str, sample: Sample, device: str) -> dict:
    """Record a clip failure alongside successful predictions for auditing."""
    recording = sample.recording
    try:
        prediction, inference_s = transcribe_file(model, recording.audio_path, device)
        error = None
    except (OSError, RuntimeError, ValueError) as exc:
        # FFmpeg errors can include several lines of build information.
        lines = str(exc).strip().splitlines()
        error = f"{type(exc).__name__}: {lines[-1]}" if lines else type(exc).__name__
        prediction, inference_s = None, None
    return {
        "model": model_name,
        "audio_id": recording.audio_id,
        "reference": recording.reference,
        "prediction": prediction,
        "duration_s": sample.duration_s,
        "inference_s": inference_s,
        "error": error,
    }


def main() -> None:
    """Execute the LibriSpeech benchmark locally with the notebook defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    project_dir = Path(__file__).resolve().parents[1]
    parser.add_argument("--samples", type=int, default=50, help="Number of clips to sample (default: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument("--data-dir", type=Path, default=project_dir / "data", help="Dataset cache location")
    parser.add_argument("--output-dir", type=Path, default=project_dir, help="Parent of results/ and report/")
    args = parser.parse_args()

    device = choose_device()
    print(runtime_description(device))
    recordings = index_recordings(prepare_dataset(args.data_dir))
    samples = select_samples(recordings, args.samples, args.seed)
    duration_s = sum(sample.duration_s for sample in samples)
    print(f"Selected {len(samples)} of {len(recordings)} recordings ({duration_s:.2f} seconds).")

    def print_preview(row: dict) -> None:
        print(f"\n{row['model']} preview of {row['audio_id']}\nReference: {row['reference']}")
        print(f"Prediction: {row['prediction']}" if row["error"] is None else row["error"])

    attempts = run_benchmark(samples, device, print_preview)
    results_dir = args.output_dir / "results"
    paired, summary, failures = write_results(attempts, results_dir, MODELS)
    if not failures.empty:
        print(failures.to_string(index=False))
    figures = save_figures(paired, summary, results_dir / "figures")
    template = (project_dir / "report/project_report.md").read_text(encoding="utf-8")
    report_path = write_report(
        template, args.output_dir / "report", paired, summary, failures,
        len(recordings), len(samples), duration_s, args.seed, runtime_description(device),
    )
    print(format_summary(summary).to_string(index=False))
    print(f"Completed report: {report_path}")
    print(f"Submission archive: {build_submission_zip(args.output_dir, report_path, figures)}")


if __name__ == "__main__":
    main()
