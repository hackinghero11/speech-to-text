"""Tests for LibriSpeech pairing and paired transcript evaluation."""

import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import soundfile as sf

from src.dataset import DATASET_FOLDER, index_recordings, prepare_dataset, select_samples
from src.evaluation import normalize_text, score_transcript, write_results


class TranscriptScoringTests(unittest.TestCase):
    def test_normalization_preserves_word_boundaries(self):
        self.assertEqual(normalize_text("  DON’T, stop—now!\nＦｏｘ's  "), "dont stop now foxs")

    def test_case_and_punctuation_only_differences_score_as_exact(self):
        scores = score_transcript("DON'T STOP", "Don't stop!")
        self.assertEqual(scores["wer"], 0)
        self.assertEqual(scores["cer"], 0)
        self.assertEqual(scores["observed_errors"], "Exact match")

    def test_counts_each_word_edit(self):
        cases = (
            ("red wolf jumps", (1, 0, 0), "Substitution (fox → wolf)"),
            ("red fox", (0, 1, 0), "Deletion (jumps)"),
            ("the red fox jumps", (0, 0, 1), "Insertion (the)"),
        )
        for prediction, counts, description in cases:
            with self.subTest(prediction=prediction):
                scores = score_transcript("red fox jumps", prediction)
                self.assertEqual((scores["substitutions"], scores["deletions"], scores["insertions"]), counts)
                self.assertAlmostEqual(scores["wer"], 1 / 3)
                self.assertEqual(scores["observed_errors"], description)

    def test_known_character_error_rate(self):
        scores = score_transcript("cat", "cut")
        self.assertEqual(scores["reference_characters"], 3)
        self.assertAlmostEqual(scores["cer"], 1 / 3)

    def test_empty_prediction_counts_missing_words(self):
        scores = score_transcript("two words", "")
        self.assertEqual(scores["deletions"], 2)
        self.assertEqual(scores["wer"], 1)

    def test_rejects_empty_normalized_reference(self):
        with self.assertRaisesRegex(ValueError, "reference"):
            score_transcript("...", "silence")

    def test_paired_comparison_aggregates_counts_and_excludes_unpaired_successes(self):
        attempts = pd.DataFrame([
            ("tiny.en", "a", "cat", "bat", 1.0, 0.4, None),
            ("tiny.en", "b", "a b c d", "a b c d", 2.0, 0.5, None),
            ("tiny.en", "c", "failed elsewhere", "different", 3.0, 8.0, None),
            ("base.en", "a", "cat", "cat", 1.0, 0.5, None),
            ("base.en", "b", "a b c d", "a b c d", 2.0, 0.7, None),
            ("base.en", "c", "failed elsewhere", None, 3.0, None, "Decode failed"),
        ], columns=["model", "audio_id", "reference", "prediction", "duration_s", "inference_s", "error"])
        with TemporaryDirectory() as directory:
            paired, summary, failures = write_results(attempts, Path(directory), {"tiny.en": 39, "base.en": 74})
            tiny_attempts = pd.read_csv(Path(directory) / "transcriptions_tiny.csv")
        self.assertEqual(paired["audio_id"].tolist(), ["a", "b", "a", "b"])
        self.assertEqual(tiny_attempts["paired"].tolist(), [True, True, False])
        self.assertEqual(failures["audio_id"].tolist(), ["c"])
        tiny = summary.iloc[0]
        self.assertAlmostEqual(tiny.wer, 1 / 5)
        self.assertAlmostEqual(tiny.cer, 1 / 10)
        self.assertAlmostEqual(tiny.real_time_factor, 0.9 / 3)
        self.assertEqual(tiny.perfect_recordings, 1)
        self.assertEqual(tiny.perfect_pct, 50)

    def test_no_shared_success_still_saves_failed_attempts(self):
        attempts = pd.DataFrame([
            {"model": model, "audio_id": "a", "reference": "hello", "prediction": None,
             "duration_s": 1.0, "inference_s": None, "error": "Decode failed"}
            for model in ("tiny.en", "base.en")
        ])
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "No recording"):
                write_results(attempts, Path(directory), {"tiny.en": 39, "base.en": 74})
            failures = pd.read_csv(Path(directory) / "failed_recordings.csv")
        self.assertEqual(len(failures), 2)


class DatasetTests(unittest.TestCase):
    def test_nested_recordings_match_ids_and_sample_reproducibly(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            chapter = root / "17" / "19"
            chapter.mkdir(parents=True)
            (chapter / "17-19.trans.txt").write_text("17-19-0002 SECOND\n17-19-0001 FIRST\n", encoding="utf-8")
            for index in (1, 2):
                sf.write(chapter / f"17-19-{index:04d}.flac", np.zeros(8_000), 16_000)
            records = index_recordings(root)
            self.assertEqual([record.reference for record in records], ["FIRST", "SECOND"])
            samples = select_samples(records, 2, 42)
            self.assertEqual(samples, select_samples(list(reversed(records)), 2, 42))
            self.assertEqual([sample.duration_s for sample in samples], [0.5, 0.5])
            with self.assertRaisesRegex(ValueError, "Sample count"):
                select_samples(records, 3, 42)

    def test_unmatched_transcript_fails_with_utterance_id(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "chapter.trans.txt").write_text("present Hello\nmissing Goodbye\n", encoding="utf-8")
            (root / "present.flac").touch()
            with self.assertRaisesRegex(ValueError, "missing"):
                index_recordings(root)

    def test_cached_archive_extracts_and_is_reused(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "fixture"
            sample.mkdir()
            (sample / "chapter.trans.txt").write_text("clip HELLO\n", encoding="utf-8")
            (sample / "clip.flac").touch()
            with tarfile.open(root / "test-clean.tar.gz", "w:gz") as archive:
                archive.add(sample, arcname=DATASET_FOLDER.as_posix())
            with patch("src.dataset.urlopen") as download:
                extracted = prepare_dataset(root)
                self.assertEqual(extracted, prepare_dataset(root))
                download.assert_not_called()
            self.assertEqual(index_recordings(extracted)[0].reference, "HELLO")


if __name__ == "__main__":
    unittest.main()
