"""Download, index, and sample the LibriSpeech test-clean split."""

import random
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import soundfile as sf


DATASET_URLS = (
    "https://openslr.trmal.net/resources/12/test-clean.tar.gz",
    "https://openslr.elda.org/resources/12/test-clean.tar.gz",
)
DATASET_FOLDER = Path("LibriSpeech/test-clean")


@dataclass(frozen=True)
class Recording:
    audio_id: str
    audio_path: Path
    reference: str


@dataclass(frozen=True)
class Sample:
    recording: Recording
    duration_s: float


def index_recordings(dataset_root: Path) -> list[Recording]:
    """Match FLAC files and transcript lines by utterance ID."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_root}")
    references = {}
    for transcript in sorted(dataset_root.rglob("*.trans.txt")):
        for line_number, line in enumerate(transcript.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Invalid transcript at {transcript}:{line_number}")
            audio_id, text = parts
            if audio_id in references:
                raise ValueError(f"Duplicate transcript ID: {audio_id}")
            references[audio_id] = text.strip()

    audio_paths = {}
    for audio_path in dataset_root.rglob("*.flac"):
        if audio_path.stem in audio_paths:
            raise ValueError(f"Duplicate audio ID: {audio_path.stem}")
        audio_paths[audio_path.stem] = audio_path
    if not audio_paths or not references:
        raise ValueError(f"Expected FLAC files and *.trans.txt files under {dataset_root}")
    missing_transcripts = sorted(audio_paths.keys() - references.keys())
    missing_audio = sorted(references.keys() - audio_paths.keys())
    if missing_transcripts or missing_audio:
        raise ValueError(
            f"Dataset has {len(missing_transcripts)} audio files without transcripts "
            f"({missing_transcripts[:3]}) and {len(missing_audio)} transcripts "
            f"without audio files ({missing_audio[:3]})."
        )
    return [Recording(audio_id, audio_paths[audio_id], references[audio_id]) for audio_id in sorted(audio_paths)]


def prepare_dataset(data_dir: Path) -> Path:
    """Reuse an extracted split or archive, downloading only when needed."""
    dataset_root = data_dir / DATASET_FOLDER
    if dataset_root.is_dir() and any(dataset_root.iterdir()):
        return dataset_root

    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "test-clean.tar.gz"
    with TemporaryDirectory(dir=data_dir, prefix="test-clean-") as temporary:
        staging = Path(temporary)
        if not archive_path.is_file():
            errors = []
            for url in DATASET_URLS:
                try:
                    print(f"Downloading LibriSpeech test-clean from {url}")
                    downloaded = staging / archive_path.name
                    with urlopen(url, timeout=90) as response, downloaded.open("wb") as target:
                        shutil.copyfileobj(response, target, length=1024 * 1024)
                    downloaded.replace(archive_path)
                    break
                except OSError as error:
                    errors.append(f"{url}: {error}")
            else:
                raise RuntimeError("Could not download LibriSpeech. " + " | ".join(errors))

        try:
            with tarfile.open(archive_path, "r:gz") as archive:
                archive.extractall(staging, filter="data")
            index_recordings(staging / DATASET_FOLDER)
        except (tarfile.TarError, EOFError, OSError, ValueError) as error:
            raise RuntimeError(f"Could not extract a complete test-clean split from {archive_path}.") from error

        dataset_root.parent.mkdir(parents=True, exist_ok=True)
        if dataset_root.is_dir() and not any(dataset_root.iterdir()):
            dataset_root.rmdir()
        if not dataset_root.exists():
            (staging / DATASET_FOLDER).replace(dataset_root)
    return dataset_root


def select_samples(recordings: list[Recording], count: int = 50, seed: int = 42) -> list[Sample]:
    """Select the same IDs for a given count and seed regardless of input order."""
    if not 1 <= count <= len(recordings):
        raise ValueError(f"Sample count must be between 1 and {len(recordings)}, got {count}.")
    ordered = sorted(recordings, key=lambda recording: recording.audio_id)
    selected = random.Random(seed).sample(ordered, count)
    samples = []
    for recording in selected:
        duration_s = sf.info(recording.audio_path).duration
        if duration_s <= 0:
            raise ValueError(f"Expected positive audio duration: {recording.audio_path}")
        samples.append(Sample(recording, duration_s))
    return samples
