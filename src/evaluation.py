"""Score text, compare paired recordings, and write the measured report."""

import unicodedata
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Mapping
from zipfile import ZIP_DEFLATED, ZipFile

import jiwer
import pandas as pd


RESULTS_MARKER = "<!-- EXPERIMENT_RESULTS -->"
TRANSCRIPTION_FILES = {"tiny.en": "transcriptions_tiny.csv", "base.en": "transcriptions_base.csv"}


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace consistently."""
    normalized = []
    for char in unicodedata.normalize("NFKC", text).lower():
        if char in "'’":
            continue
        normalized.append(" " if unicodedata.category(char).startswith("P") else char)
    return " ".join("".join(normalized).split())


def describe_word_errors(alignment: jiwer.WordOutput) -> str:
    """Describe observed word changes from JiWER's minimum-edit alignment."""
    substitutions, insertions, deletions = jiwer.collect_error_counts(alignment)
    groups = (
        ("Substitution", [f"{before} → {after}" for before, after in substitutions]),
        ("Deletion", list(deletions)),
        ("Insertion", list(insertions)),
    )
    return " · ".join(f"{label} ({', '.join(changes)})" for label, changes in groups if changes) or "Exact match"


def score_transcript(reference: str, prediction: str) -> dict:
    """Calculate word and character metrics and retain their aggregation counts."""
    normalized_reference = normalize_text(reference)
    normalized_prediction = normalize_text(prediction)
    if not normalized_reference:
        raise ValueError("The normalized reference must contain at least one word.")
    words = jiwer.process_words(normalized_reference, normalized_prediction)
    chars = jiwer.process_characters(normalized_reference, normalized_prediction)
    return {
        "reference_normalized": normalized_reference,
        "prediction_normalized": normalized_prediction,
        "wer": words.wer,
        "cer": chars.cer,
        "substitutions": words.substitutions,
        "deletions": words.deletions,
        "insertions": words.insertions,
        "reference_words": words.hits + words.substitutions + words.deletions,
        "character_errors": chars.substitutions + chars.deletions + chars.insertions,
        "reference_characters": chars.hits + chars.substitutions + chars.deletions,
        "observed_errors": describe_word_errors(words),
    }


def summarize_models(paired: pd.DataFrame, models: Mapping[str, int]) -> pd.DataFrame:
    """Calculate duration-weighted RTF and corpus-level error rates on shared IDs."""
    rows = []
    for model, parameters_m in models.items():
        clips = paired.loc[paired["model"].eq(model)]
        substitutions, deletions, insertions = (
            int(clips[field].sum()) for field in ("substitutions", "deletions", "insertions")
        )
        total_time = clips["inference_s"].sum()
        duration = clips["duration_s"].sum()
        perfect = int(clips["wer"].eq(0).sum())
        reference_words = int(clips["reference_words"].sum())
        reference_chars = int(clips["reference_characters"].sum())
        rows.append({
            "model": model,
            "parameters_m": parameters_m,
            "evaluated_recordings": len(clips),
            "wer": (substitutions + deletions + insertions) / reference_words,
            "cer": clips["character_errors"].sum() / reference_chars,
            "avg_inference_s": clips["inference_s"].mean(),
            "total_inference_s": total_time,
            "real_time_factor": total_time / duration,
            "perfect_recordings": perfect,
            "perfect_pct": 100 * perfect / len(clips),
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
        })
    return pd.DataFrame(rows)


def write_results(
    attempts: pd.DataFrame, results_dir: Path, models: Mapping[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Save all attempts and score only the intersection for the model comparison."""
    results_dir.mkdir(parents=True, exist_ok=True)
    successes = attempts.loc[attempts["error"].isna()]
    success_counts = successes.groupby("audio_id")["model"].nunique()
    shared_ids = success_counts.index[success_counts.eq(len(models))]
    scores = pd.DataFrame([
        score_transcript(row.reference, row.prediction) for row in successes.itertuples()
    ], index=successes.index)
    scored = attempts.join(scores)
    scored["paired"] = scored["error"].isna() & scored["audio_id"].isin(shared_ids)
    for model in models:
        scored.loc[scored["model"].eq(model)].to_csv(results_dir / TRANSCRIPTION_FILES[model], index=False)
    failures = scored.loc[scored["error"].notna(), ["model", "audio_id", "error"]]
    failures.to_csv(results_dir / "failed_recordings.csv", index=False)
    paired = scored.loc[scored["paired"]].copy()
    if paired.empty:
        raise RuntimeError(f"No recording was transcribed successfully by both models. See {results_dir / 'failed_recordings.csv'}.")
    summary = summarize_models(paired, models)
    summary.to_csv(results_dir / "model_comparison.csv", index=False)
    return paired, summary, failures


EXAMPLE_COLUMNS = ["audio_id", "model", "reference", "prediction", "wer", "observed_errors"]


def error_examples(paired: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Select up to five perfect and hardest clips per model, plus examples by edit type."""
    examples = {}
    for model, clips in paired.groupby("model", sort=False):
        ordered = clips.sort_values(["wer", "audio_id"], ascending=[False, True])
        examples[f"{model} exact matches"] = ordered.loc[ordered["wer"].eq(0), EXAMPLE_COLUMNS].head(5)
        examples[f"{model} highest WER"] = ordered[EXAMPLE_COLUMNS].head(5)
    for field in ("substitutions", "deletions", "insertions"):
        ordered = paired.loc[paired[field].gt(0)].sort_values([field, "audio_id", "model"], ascending=[False, True, True])
        examples[field.capitalize()] = ordered[EXAMPLE_COLUMNS].head(3)
    return examples


def comparison_text(summary: pd.DataFrame) -> str:
    """Describe measured accuracy, speed, and checkpoint size together."""
    fastest = summary.sort_values("avg_inference_s").iloc[0]
    most_accurate = summary.sort_values("wer").iloc[0]
    smallest = summary.sort_values("parameters_m").iloc[0]
    if summary["wer"].nunique() == 1:
        accuracy = f"Both models had a WER of {most_accurate.wer:.2%}."
    else:
        gap = 100 * (summary["wer"].max() - most_accurate.wer)
        accuracy = f"{most_accurate.model} had the lowest WER ({most_accurate.wer:.2%}), a gap of {gap:.2f} percentage points."
    if summary["avg_inference_s"].nunique() == 1:
        speed = f"Both models averaged {fastest.avg_inference_s:.4f} seconds per clip."
    else:
        speed = f"{fastest.model} was fastest at {fastest.avg_inference_s:.4f} seconds per clip on this runtime."
    best_cer = summary.loc[summary["cer"].eq(summary["cer"].min())]
    cer = (f"Both models had a CER of {best_cer.iloc[0].cer:.2%}." if len(best_cer) == len(summary)
           else f"{best_cer.iloc[0].model} had the lowest CER ({best_cer.iloc[0].cer:.2%}).")
    return f"{accuracy} {cer} {speed} {smallest.model} was the smallest checkpoint ({smallest.parameters_m} million parameters)."


def markdown_table(table: pd.DataFrame) -> str:
    """Render a portable Markdown table with escaped transcript cells."""
    def row(cells) -> str:
        escaped = [escape(str(cell)).replace("|", "&#124;").replace("\n", " ") for cell in cells]
        return "| " + " | ".join(escaped) + " |"

    return "\n".join([row(table.columns), row(["---"] * len(table.columns)),
                      *(row(values) for values in table.itertuples(index=False, name=None))])


def format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Present raw summary metrics with units and readable labels."""
    table = summary.copy()
    table["wer"] = table["wer"].map("{:.2%}".format)
    table["cer"] = table["cer"].map("{:.2%}".format)
    table["perfect_pct"] = table["perfect_pct"].map("{:.2f}%".format)
    for column in ("avg_inference_s", "total_inference_s", "real_time_factor"):
        table[column] = table[column].map("{:.4f}".format)
    return table.rename(columns={
        "model": "Model", "parameters_m": "Parameters (M)", "evaluated_recordings": "Clips",
        "wer": "WER", "cer": "CER", "avg_inference_s": "Mean (s)", "total_inference_s": "Total (s)",
        "real_time_factor": "RTF", "perfect_recordings": "Exact clips", "perfect_pct": "Exact (%)",
        "substitutions": "Substitutions", "deletions": "Deletions", "insertions": "Insertions",
    })


def write_report(
    template: str, report_dir: Path, paired: pd.DataFrame, summary: pd.DataFrame,
    failures: pd.DataFrame, available: int, selected_count: int, selected_duration: float,
    seed: int, runtime: str,
) -> Path:
    """Replace the report placeholder with the measured comparison and error analysis."""
    if template.count(RESULTS_MARKER) != 1:
        raise ValueError("The report template must contain exactly one results marker.")
    paired_count = int(summary.iloc[0].evaluated_recordings)
    sections = [
        f"The experiment selected {selected_count} of {available} recordings with seed {seed}. "
        f"The selected audio totaled {selected_duration:.2f} seconds. Both models successfully transcribed "
        f"{paired_count} clips, so {selected_count - paired_count} selected clips were excluded from the comparison. "
        f"Runtime environment — {runtime}.",
        "### Model comparison",
        markdown_table(format_summary(summary)),
        comparison_text(summary),
        "### Figures",
        "- [Word error rate](../results/figures/wer_comparison.png)\n"
        "- [Character error rate](../results/figures/cer_comparison.png)\n"
        "- [Mean transcription time](../results/figures/inference_time.png)\n"
        "- [Recording-level WER distribution](../results/figures/wer_distribution.png)\n"
        "- [Word edit counts](../results/figures/edit_counts.png)\n"
        "- [Audio duration and transcription time](../results/figures/duration_vs_inference.png)",
        "### Error analysis",
        ("No transcription attempts failed." if failures.empty else
         f"{len(failures)} transcription attempts failed. See [failed recordings](../results/failed_recordings.csv) for IDs and messages."),
    ]
    for title, examples in error_examples(paired).items():
        sections.append(f"#### {title}")
        if examples.empty:
            sections.append("No examples in the paired sample.")
        else:
            table = examples.copy()
            table["wer"] = table["wer"].map("{:.2%}".format)
            sections.append(markdown_table(table))
    # Strip the draft wording between the results marker and the next report section.
    head, draft = template.split(RESULTS_MARKER, maxsplit=1)
    _, suffix = draft.split("\n## Limitations", maxsplit=1)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "project_report_completed.md"
    report_path.write_text(head + "\n\n".join(sections) + "\n\n## Limitations" + suffix, encoding="utf-8")
    return report_path


def build_submission_zip(output_dir: Path, report_path: Path, figures: list[Path]) -> Path:
    """Package the current benchmark outputs while preserving report-relative paths."""
    result_dir = output_dir / "results"
    result_files = [*TRANSCRIPTION_FILES.values(), "model_comparison.csv", "failed_recordings.csv"]
    inputs = [*(result_dir / name for name in result_files), *figures, report_path]
    archive_path = output_dir / "speech_to_text_submission.zip"
    with TemporaryDirectory(dir=output_dir, prefix=".submission-") as staging:
        temporary_path = Path(staging) / archive_path.name
        with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as archive:
            for path in inputs:
                archive.write(path, arcname=path.relative_to(output_dir))
        temporary_path.replace(archive_path)
    return archive_path
