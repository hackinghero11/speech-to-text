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

The experiment selected 50 of 2620 recordings with seed 42. The selected audio totaled 369.17 seconds. Both models successfully transcribed 50 clips, so 0 selected clips were excluded from the comparison. Runtime environment — CUDA (NVIDIA GeForce RTX 4060 Laptop GPU, FP16), Windows, Python 3.12.16, PyTorch 2.8.0+cu128, Whisper 20250625.

### Model comparison

| Model | Parameters (M) | Clips | WER | CER | Mean (s) | Total (s) | RTF | Exact clips | Exact (%) | Substitutions | Deletions | Insertions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiny.en | 39 | 50 | 6.33% | 2.57% | 1.7687 | 88.4372 | 0.2396 | 24 | 48.00% | 47 | 11 | 5 |
| base.en | 74 | 50 | 5.12% | 2.24% | 1.8342 | 91.7121 | 0.2484 | 27 | 54.00% | 39 | 5 | 7 |

base.en had the lowest WER (5.12%), a gap of 1.20 percentage points. base.en had the lowest CER (2.24%). tiny.en was fastest at 1.7687 seconds per clip on this runtime. tiny.en was the smallest checkpoint (39 million parameters).

### Figures

- [Word error rate](../results/figures/wer_comparison.png)
- [Character error rate](../results/figures/cer_comparison.png)
- [Mean transcription time](../results/figures/inference_time.png)
- [Recording-level WER distribution](../results/figures/wer_distribution.png)
- [Word edit counts](../results/figures/edit_counts.png)
- [Audio duration and transcription time](../results/figures/duration_vs_inference.png)

### Error analysis

No transcription attempts failed.

#### tiny.en exact matches

| audio_id | model | reference | prediction | wer | observed_errors |
| --- | --- | --- | --- | --- | --- |
| 1089-134686-0026 | tiny.en | THE RECTOR DID NOT ASK FOR A CATECHISM TO HEAR THE LESSON FROM | The rector did not ask for a catechism to hear the lesson from. | 0.00% | Exact match |
| 1188-133604-0038 | tiny.en | BUT NOW HERE IS A SUBJECT OF WHICH YOU WILL WONDER AT FIRST WHY TURNER DREW IT AT ALL | But now here is a subject of which you will wonder at first why Turner drew it at all. | 0.00% | Exact match |
| 121-121726-0013 | tiny.en | TIED TO A WOMAN | Tied to a woman. | 0.00% | Exact match |
| 1221-135766-0006 | tiny.en | THEY WERE NOW ILLUMINATED BY THE MORNING RADIANCE OF A YOUNG CHILD&#x27;S DISPOSITION BUT LATER IN THE DAY OF EARTHLY EXISTENCE MIGHT BE PROLIFIC OF THE STORM AND WHIRLWIND | They were now illuminated by the morning radiance of a young child&#x27;s disposition, but later in the day of earthly existence might be prolific of the storm and whirlwind. | 0.00% | Exact match |
| 1320-122617-0030 | tiny.en | SO CHOOSE FOR YOURSELF TO MAKE A RUSH OR TARRY HERE | So choose for yourself to make a rush or tarry here. | 0.00% | Exact match |

#### tiny.en highest WER

| audio_id | model | reference | prediction | wer | observed_errors |
| --- | --- | --- | --- | --- | --- |
| 1580-141084-0030 | tiny.en | JUST CLOSE THE DOOR SAID HOLMES | Just close the door, sit homes. | 33.33% | Substitution (said holmes → sit homes) |
| 4992-41806-0005 | tiny.en | NEXT CAME OLIVE&#x27;S TURN TO HELP IN THE CEREMONIES | Next came all of Stern to help in the ceremonies. | 33.33% | Substitution (olives turn → of stern) · Insertion (all) |
| 7176-92135-0009 | tiny.en | AND I SHOULD BEGIN WITH A SHORT HOMILY ON SOLILOQUY | and I should begin with a short homily on the look wave. | 30.00% | Substitution (soliloquy → wave) · Insertion (the look) |
| 7729-102255-0000 | tiny.en | THE BOGUS LEGISLATURE NUMBERED THIRTY SIX MEMBERS | The bogus legislature numbered 36 members. | 28.57% | Substitution (thirty → 36) · Deletion (six) |
| 1580-141083-0022 | tiny.en | I AM AFRAID THERE ARE NO SIGNS HERE SAID HE | I&#x27;m afraid there are no signs here, said he. | 20.00% | Substitution (i → im) · Deletion (am) |

#### base.en exact matches

| audio_id | model | reference | prediction | wer | observed_errors |
| --- | --- | --- | --- | --- | --- |
| 1089-134686-0026 | base.en | THE RECTOR DID NOT ASK FOR A CATECHISM TO HEAR THE LESSON FROM | The rector did not ask for a catechism to hear the lesson from. | 0.00% | Exact match |
| 121-121726-0013 | base.en | TIED TO A WOMAN | Tied to a woman. | 0.00% | Exact match |
| 1221-135766-0006 | base.en | THEY WERE NOW ILLUMINATED BY THE MORNING RADIANCE OF A YOUNG CHILD&#x27;S DISPOSITION BUT LATER IN THE DAY OF EARTHLY EXISTENCE MIGHT BE PROLIFIC OF THE STORM AND WHIRLWIND | They were now illuminated by the morning radiance of a young child&#x27;s disposition, but later in the day of earthly existence might be prolific of the storm and whirlwind. | 0.00% | Exact match |
| 1580-141083-0049 | base.en | ANYONE IN THE ROOM COULD GET OUT YES SIR | Anyone in the room could get out? Yes, sir. | 0.00% | Exact match |
| 1580-141084-0008 | base.en | I CANNOT ALLOW THE EXAMINATION TO BE HELD IF ONE OF THE PAPERS HAS BEEN TAMPERED WITH THE SITUATION MUST BE FACED | I cannot allow the examination to be held if one of the papers has been tampered with. The situation must be faced. | 0.00% | Exact match |

#### base.en highest WER

| audio_id | model | reference | prediction | wer | observed_errors |
| --- | --- | --- | --- | --- | --- |
| 1580-141084-0030 | base.en | JUST CLOSE THE DOOR SAID HOLMES | Just close the doors at homes. | 50.00% | Substitution (door said holmes → doors at homes) |
| 7176-92135-0009 | base.en | AND I SHOULD BEGIN WITH A SHORT HOMILY ON SOLILOQUY | and I should begin with a short homily on the little liquid. | 30.00% | Substitution (soliloquy → liquid) · Insertion (the little) |
| 7729-102255-0000 | base.en | THE BOGUS LEGISLATURE NUMBERED THIRTY SIX MEMBERS | The bogus legislature numbered 36 members. | 28.57% | Substitution (thirty → 36) · Deletion (six) |
| 7176-92135-0045 | base.en | LORD JOHN TAKING OUT GOLD CIGARETTE CASE FROM HIS LEFT HAND UPPER WAISTCOAT POCKET | Laura John taking out gold cigarette case from his left hand upper waist coast pocket. | 21.43% | Substitution (lord → laura, waistcoat → coast) · Insertion (waist) |
| 8455-210777-0057 | base.en | BUT IN THEIR SELECTION OF A CONSTITUTION THE BRITANNULISTS HAVE UNFORTUNATELY ALLOWED THEMSELVES BUT ONE DELIBERATIVE ASSEMBLY AND HENCE HAVE SPRUNG THEIR PRESENT DIFFICULTIES | But in their selection of a constitution, the Britain new lists have unfortunately allowed themselves but one deliberate assembly, and hence has sprung their present difficulties. | 20.83% | Substitution (britannulists → lists, deliberative → deliberate, have → has) · Insertion (britain new) |

#### Substitutions

| audio_id | model | reference | prediction | wer | observed_errors |
| --- | --- | --- | --- | --- | --- |
| 121-123859-0001 | base.en | O TIS THE FIRST TIS FLATTERY IN MY SEEING AND MY GREAT MIND MOST KINGLY DRINKS IT UP MINE EYE WELL KNOWS WHAT WITH HIS GUST IS GREEING AND TO HIS PALATE DOTH PREPARE THE CUP IF IT BE POISON&#x27;D TIS THE LESSER SIN THAT MINE EYE LOVES IT AND DOTH FIRST BEGIN | Oh, Tis the first! Tis flattery in my scene, and my great mind most Kingly drinks it up. Mine I well knows what with his gust is green, and to his palette doth prepare the cup, if it be poisoned, Tis the lesser sin, that mine I loves it, and doth first begin. | 13.21% | Substitution (o → oh, seeing → scene, eye → i, greeing → green, palate → palette, poisond → poisoned) |
| 121-123859-0001 | tiny.en | O TIS THE FIRST TIS FLATTERY IN MY SEEING AND MY GREAT MIND MOST KINGLY DRINKS IT UP MINE EYE WELL KNOWS WHAT WITH HIS GUST IS GREEING AND TO HIS PALATE DOTH PREPARE THE CUP IF IT BE POISON&#x27;D TIS THE LESSER SIN THAT MINE EYE LOVES IT AND DOTH FIRST BEGIN | Oh, Tis the first, Tis flattery in my scene, and my great mind most Kingly drinks it up. Mine I well knows what with his gust is green, and to his pallet-doth prepare the cup, if it be poisoned, Tis the lesser sin, that mine I loves it, and doth first begin. | 13.21% | Substitution (o → oh, seeing → scene, eye → i, greeing → green, palate → pallet, poisond → poisoned) |
| 1188-133604-0044 | tiny.en | IT WILL BE WELL FOR YOU IF YOU JOIN NOT WITH THOSE WHO INSTEAD OF KITES FLY FALCONS WHO INSTEAD OF OBEYING THE LAST WORDS OF THE GREAT CLOUD SHEPHERD TO FEED HIS SHEEP LIVE THE LIVES HOW MUCH LESS THAN VANITY OF THE WAR WOLF AND THE GIER EAGLE | It will be well for you, if you join not with those who instead of kites fly falcons, who instead of obeying the last words of the great cloud shepherd, defeat his sheep, live the lives. much less than vanity of the warwolf in the gear eagle. | 14.00% | Substitution (to → defeat, war wolf → warwolf in, gier → gear) · Deletion (feed, how, and) |

#### Deletions

| audio_id | model | reference | prediction | wer | observed_errors |
| --- | --- | --- | --- | --- | --- |
| 1188-133604-0044 | tiny.en | IT WILL BE WELL FOR YOU IF YOU JOIN NOT WITH THOSE WHO INSTEAD OF KITES FLY FALCONS WHO INSTEAD OF OBEYING THE LAST WORDS OF THE GREAT CLOUD SHEPHERD TO FEED HIS SHEEP LIVE THE LIVES HOW MUCH LESS THAN VANITY OF THE WAR WOLF AND THE GIER EAGLE | It will be well for you, if you join not with those who instead of kites fly falcons, who instead of obeying the last words of the great cloud shepherd, defeat his sheep, live the lives. much less than vanity of the warwolf in the gear eagle. | 14.00% | Substitution (to → defeat, war wolf → warwolf in, gier → gear) · Deletion (feed, how, and) |
| 4446-2271-0013 | base.en | DO YOU KNOW I THOUGHT THE DANCE A BIT CONSCIOUS TO NIGHT FOR THE FIRST TIME | You know, I thought the dance a bit conscious tonight for the first time. . | 18.75% | Substitution (to → tonight) · Deletion (do, night) |
| 4446-2271-0013 | tiny.en | DO YOU KNOW I THOUGHT THE DANCE A BIT CONSCIOUS TO NIGHT FOR THE FIRST TIME | You know, I thought the dance a bit conscious tonight, for the first time. | 18.75% | Substitution (to → tonight) · Deletion (do, night) |

#### Insertions

| audio_id | model | reference | prediction | wer | observed_errors |
| --- | --- | --- | --- | --- | --- |
| 5142-36377-0025 | base.en | SILAS SLUNK AWAY WITHOUT A WORD OF PROTEST AMBROSE STOOD HIS GROUND EVIDENTLY BENT ON MAKING HIS PEACE WITH NAOMI BEFORE HE LEFT HER SEEING THAT I WAS IN THE WAY I WALKED ASIDE TOWARD A GLASS DOOR AT THE LOWER END OF THE ROOM | Silas slunk away without a word of protest. Ambrose stood his ground, evidently bent on making his piece when they owe me before he left her. Seeing that I was in the way, I walked aside toward a glass door at the lower end of the room. | 11.11% | Substitution (peace with naomi → they owe me) · Insertion (piece when) |
| 7176-92135-0009 | base.en | AND I SHOULD BEGIN WITH A SHORT HOMILY ON SOLILOQUY | and I should begin with a short homily on the little liquid. | 30.00% | Substitution (soliloquy → liquid) · Insertion (the little) |
| 7176-92135-0009 | tiny.en | AND I SHOULD BEGIN WITH A SHORT HOMILY ON SOLILOQUY | and I should begin with a short homily on the look wave. | 30.00% | Substitution (soliloquy → wave) · Insertion (the look) |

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
