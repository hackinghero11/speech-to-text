# Speech-to-Text Conversion Using Whisper and LibriSpeech

## Abstract

This project evaluates pretrained Whisper models for English automatic speech recognition. The experiment runs the `tiny.en` and `base.en` checkpoints on the same seeded sample of LibriSpeech `test-clean` recordings. It compares corpus word error rate, character error rate, latency, model size, and the share of exact transcripts. Word-level alignments show which words each model replaced, omitted, or added. The workflow also includes an audio upload demonstration and generates the result tables, figures, and completed report from the benchmark run.

## Introduction

Automatic speech recognition (ASR) converts an audio recording into written text. Applications include captions, searchable recordings, and dictation. These applications have different latency and accuracy needs. Comparing two checkpoints from the same model family on the same utterances gives a practical way to study those needs under a common set of decoding conditions.

## Problem statement

Given an English audio clip, produce a transcript and compare it with a reference transcript supplied by the dataset. The experiment asks how `tiny.en` and `base.en` differ in word accuracy, output timing, and parameter count on sampled clean read speech.

## Objectives

- Build a reproducible pipeline for pairing, sampling, and transcribing LibriSpeech recordings.
- Compare two pretrained Whisper checkpoints using identical audio and decoding settings.
- Measure corpus-level error rates, speed, and exact transcript rates.
- Inspect observed alignment errors and demonstrate transcription on user-supplied audio.

## Literature and technical background

### Automatic speech recognition fundamentals

Speech digitization represents a waveform as a sequence of amplitude samples. A recognizer turns those samples into a representation that exposes useful acoustic information, then predicts the text that best fits the signal and its linguistic context. Recognition is typically evaluated against a reference transcript with edit distance. A reference and prediction can convey similar meaning and still differ under an exact word metric. [JiWER documentation](https://jitsi.github.io/jiwer/)

### Whisper Transformer architecture

Whisper is an encoder-decoder Transformer pretrained on audio paired with text. At inference, FFmpeg decodes and resamples the audio to a mono 16 kHz waveform. Whisper converts the waveform to a log-Mel spectrogram and feeds padded or sliced windows of features to the model. A spectrogram describes how signal energy varies over time and frequency. Mel filters group frequencies on a perceptually motivated scale, and a logarithmic transform compresses the resulting energy values. Convolutional layers project the acoustic features before the Transformer encoder processes their time sequence with self-attention. The autoregressive decoder attends to the encoded audio and previously generated tokens, predicting the next token until the segment ends. The final tokens are decoded into text. The English-only `tiny.en` and `base.en` checkpoints contain approximately 39 million and 74 million parameters, respectively. This experiment runs the released weights as supplied. It performs no training or fine-tuning. [Whisper research paper](https://arxiv.org/abs/2212.04356), [Whisper repository](https://github.com/openai/whisper)

## Dataset description

LibriSpeech is a corpus of segmented, aligned 16 kHz English speech from public-domain LibriVox audiobooks. This experiment uses the `test-clean` split and pairs each FLAC filename with its corresponding line in a chapter-level transcript file by utterance ID. OpenSLR distributes the dataset under CC BY 4.0. [OpenSLR, LibriSpeech ASR corpus](https://www.openslr.org/12/)

## System architecture

```mermaid
flowchart LR
    A[Audio input] --> B[Audio preprocessing]
    B --> C[Log-Mel spectrogram]
    C --> D[Whisper Transformer encoder]
    D --> E[Autoregressive Transformer decoder]
    E --> F[Text output]
    F --> G[Text normalization]
    H[LibriSpeech reference transcript] --> G
    G --> I[WER and CER evaluation]
```

Audio preprocessing decodes and resamples the waveform. The encoder and decoder generate a transcript from the acoustic features. During evaluation, prediction and reference pass through the same normalization before scoring.

## Methodology

1. Download and cache the `test-clean` archive and index the extracted audio and reference transcripts.
2. Sort recordings by ID and sample without replacement using seed 42 and a default sample size of 50.
3. Load each checkpoint independently. Transcribe the first selected clip for a preview and warm-up, then time every selected clip with the same decoder options. The experiment uses English transcription, zero temperature, beam size one, and independent audio windows. CUDA runs use FP16. CPU runs use FP32.
4. Measure elapsed wall-clock time from the start of each transcription call through completion. This includes FFmpeg decoding, preprocessing, and model decoding. Model loading and the separate warm-up pass are outside the measurements.
5. Apply Unicode compatibility normalization, lowercase both transcripts, remove apostrophes, replace other punctuation with spaces, and collapse whitespace. This preserves word boundaries between terms that punctuation separates.
6. Record failures and compute all comparisons on the intersection of IDs successfully transcribed by both models. Use JiWER alignment to count edit types and select observed examples.

## Evaluation metrics

**Word error rate (WER)** is `(substitutions + deletions + insertions) / total reference words`. A substitution replaces a word, a deletion omits a word, and an insertion adds a word. Corpus WER sums edit counts and reference word counts across the paired recordings before division. Insertions can make WER exceed 100%. **Character error rate (CER)** uses the same formula at character level and includes spaces after normalization. [Hugging Face Evaluate WER implementation](https://github.com/huggingface/evaluate/blob/main/metrics/wer/wer.py), [JiWER character alignment](https://jitsi.github.io/jiwer/reference/process/#jiwer.process.process_characters)

**Mean transcription time** divides the sum of per-clip times by the number of evaluated clips. **Real-time factor (RTF)** divides total transcription time by total evaluated audio duration. An RTF below 1 means the full batch took less time to transcribe than to play. **Exact transcripts** have zero recording-level WER after normalization. The exact transcript percentage divides that count by the number of paired clips.

## Experimental results

<!-- EXPERIMENT_RESULTS -->

The notebook or local benchmark generates the completed report from measured predictions and timings.

### Model comparison

The completed report includes the paired metrics and identifies the fastest model and the lowest WER and CER.

### Error analysis

The completed report lists exact matches, the clips with the highest WER, and examples of each observed word edit type.

## Limitations

- The default sample is a subset of the split. Its results characterize the sampled clips, and this study does not estimate confidence intervals.
- Read English audiobook speech gives limited evidence about spontaneous conversation, other languages, and different recording conditions.
- Edit distance measures textual differences after normalization. The scoring method can give the same edit cost to differences with very different effects on meaning.
- Latency depends on hardware, precision, software versions, operating system, and runtime load. Excluding failed clips can favor clips that are easier to decode if failures are systematic.

## Future scope

Evaluate the full test split and the more challenging `test-other` split. Use repeated runs to quantify timing variability and resampling to estimate uncertainty in the error-rate difference. A further experiment could compare streaming transcription and batched decoding with this file-by-file workflow.

## Conclusion

This experiment provides a reproducible comparison of two pretrained Whisper checkpoints for English speech recognition. Corpus error rates quantify transcript quality, while elapsed time and parameter count describe the cost of using each model. The measured comparison and observed examples above support choosing a checkpoint for a specific speed and accuracy requirement.

## References

1. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. [arXiv 2212.04356](https://arxiv.org/abs/2212.04356)
2. Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books*. [OpenSLR resource and paper](https://www.openslr.org/12/)
3. OpenAI. *Whisper implementation and checkpoint documentation*. [Whisper GitHub repository](https://github.com/openai/whisper)
4. JiWER contributors. *Word and character error rate documentation*. [JiWER documentation](https://jitsi.github.io/jiwer/)
