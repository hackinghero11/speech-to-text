"""Test the Gradio adapter without downloading model weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch, sentinel

import numpy as np
import soundfile as sf

from src.app import Transcript, TranscriptionError, create_transcriber, write_download


class TranscriberTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.audio = self.directory / "clip.wav"
        sf.write(self.audio, np.zeros(8000), 16000)

    @patch("src.app.shutil.which", return_value="ffmpeg")
    @patch("src.app.load_model", side_effect=[sentinel.tiny, sentinel.base])
    @patch("src.app.transcribe_file", return_value=("Output", 0.40))
    def test_comparison_reuses_both_models_and_the_same_audio(self, inference, load, _ffmpeg):
        transcribe = create_transcriber("cpu")
        self.assertEqual(load.call_count, 0)
        duration, single = transcribe(str(self.audio), "tiny.en", False)
        self.assertEqual(duration, 0.5)
        self.assertEqual(single, [Transcript("tiny.en", "Output", 0.40)])
        _, comparison = transcribe(str(self.audio), "tiny.en", True)
        self.assertEqual([item.model for item in comparison], ["tiny.en", "base.en"])
        transcribe(str(self.audio), "base.en", False)
        self.assertEqual(load.call_args_list, [call("tiny.en", "cpu"), call("base.en", "cpu")])
        self.assertEqual(inference.call_args_list, [
            call(sentinel.tiny, self.audio, "cpu"), call(sentinel.tiny, self.audio, "cpu"),
            call(sentinel.base, self.audio, "cpu"), call(sentinel.base, self.audio, "cpu"),
        ])

    @patch("src.app.load_model")
    def test_missing_and_corrupt_audio_fail_before_model_loading(self, load):
        transcribe = create_transcriber("cpu")
        with self.assertRaisesRegex(TranscriptionError, "Record or upload"):
            transcribe(None, "tiny.en", False)
        corrupt = self.directory / "corrupt.wav"
        corrupt.write_bytes(b"invalid WAV")
        with self.assertRaisesRegex(TranscriptionError, "could not be read"):
            transcribe(str(corrupt), "tiny.en", False)
        load.assert_not_called()

    def test_downloads_are_utf8_and_independent(self):
        output = Transcript("tiny.en", "A naïve cat", 0.4)
        single = write_download(self.directory, [output])
        newer = write_download(self.directory, [Transcript("tiny.en", "Second", 0.3)])
        comparison = write_download(self.directory, [output, Transcript("base.en", "A cat.", 0.5)])
        self.assertNotEqual(single, newer)
        self.assertEqual(single.read_text(encoding="utf-8"), "A naïve cat\n")
        self.assertEqual(comparison.read_text(encoding="utf-8"), "tiny.en\nA naïve cat\n\nbase.en\nA cat.\n")
