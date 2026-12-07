"""Create the six benchmark figures used in the notebook and report."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


COLORS = {"tiny.en": "#176B87", "base.en": "#A34F27"}


def new_figure():
    """Use a PNG canvas independent of the configured interactive backend."""
    figure = Figure(figsize=(7.2, 4.2), layout="constrained")
    FigureCanvasAgg(figure)
    return figure, figure.subplots()


def save_figures(paired: pd.DataFrame, summary: pd.DataFrame, figure_dir: Path) -> list[Path]:
    """Save labelled figures and return their paths for notebook display."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    models = summary["model"].tolist()
    colors = [COLORS[model] for model in models]
    paths = []

    def save(fig, ax, filename: str, title: str, ylabel: str, xlabel: str = "") -> None:
        ax.set(title=title, ylabel=ylabel, xlabel=xlabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE4EA", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        path = figure_dir / filename
        fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
        paths.append(path)

    for column, filename, title, label, percent in (
        ("wer", "wer_comparison.png", "Corpus word error rate", "Word error rate", True),
        ("cer", "cer_comparison.png", "Corpus character error rate", "Character error rate", True),
        ("avg_inference_s", "inference_time.png", "Mean transcription time per recording", "Time (seconds)", False),
    ):
        fig, ax = new_figure()
        bars = ax.bar(models, summary[column], color=colors, width=0.52)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        value_format = "{:.2%}" if percent else "{:.3f} s"
        ax.bar_label(bars, labels=[value_format.format(value) for value in summary[column]], padding=4)
        ax.set_ylim(0, max(summary[column].max() * 1.2, 0.01))
        save(fig, ax, filename, title, label, "Whisper checkpoint")

    fig, ax = new_figure()
    bins = np.linspace(0, max(0.1, paired["wer"].max()) * 1.001, 11)
    values = [paired.loc[paired["model"].eq(model), "wer"].to_numpy() for model in models]
    ax.hist(values, bins=bins, label=models, color=colors, edgecolor="white")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(frameon=False)
    save(fig, ax, "wer_distribution.png", "Distribution of recording-level word error rates", "Recording count", "Word error rate")

    fig, ax = new_figure()
    fields = ["substitutions", "deletions", "insertions"]
    positions = np.arange(len(fields))
    width = 0.36
    for index, model in enumerate(models):
        counts = summary.loc[summary["model"].eq(model), fields].iloc[0].to_numpy(dtype=int)
        bars = ax.bar(positions + width * (index - (len(models) - 1) / 2), counts, width, label=model, color=COLORS[model])
        ax.bar_label(bars, padding=3)
    ax.set_xticks(positions, [field.capitalize() for field in fields])
    ax.set_ylim(0, max(1, summary[fields].max().max() * 1.2))
    ax.legend(frameon=False)
    save(fig, ax, "edit_counts.png", "Word-level edit counts by model", "Number of edits", "Edit type")

    fig, ax = new_figure()
    for model in models:
        clips = paired.loc[paired["model"].eq(model)]
        ax.scatter(clips["duration_s"], clips["inference_s"], label=model, color=COLORS[model], alpha=0.75, s=29)
    ax.legend(frameon=False)
    save(fig, ax, "duration_vs_inference.png", "Audio duration versus transcription time", "Transcription time (seconds)", "Audio duration (seconds)")
    return paths
