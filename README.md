# Speech-to-Text Conversion

This project converts spoken English to text and compares two pretrained OpenAI Whisper models, `tiny.en` and `base.en`. Use the Gradio app to transcribe your own audio or the LibriSpeech benchmark to measure model accuracy and speed. The project runs inference with the released model weights and requires no API account, API key, or paid service. [Whisper](https://github.com/openai/whisper), [LibriSpeech](https://www.openslr.org/12/)

## Run the Gradio app locally

Install Python 3.12 and FFmpeg. Verify that `ffmpeg -version` works in your terminal. The app uses CUDA when PyTorch detects a compatible GPU and uses CPU otherwise. For CUDA, install a CUDA-enabled PyTorch build in the virtual environment using the installation selector. [Whisper setup](https://github.com/openai/whisper#setup), [PyTorch installation selector](https://pytorch.org/get-started/locally/)

In PowerShell, open the `speech-to-text` folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.app
```

If you already have the virtual environment, start with the install command to add Gradio. On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

1. Open the local address printed in the terminal, usually `http://127.0.0.1:7860`.
2. Upload a WAV, MP3, or FLAC file. To use your microphone, click **Record audio**, allow access if prompted, and stop the recording before submitting.
3. Pick `tiny.en` or `base.en` and click **Transcribe**. Enable **Compare both models** before submitting to see both transcripts and times side by side.
4. Check the audio duration and inference time, then click **Download TXT**. A comparison download contains both labeled transcripts.

The first request for each model may download its checkpoint. The app loads each model on demand and reuses it for later requests. Inference times include FFmpeg decoding and Whisper processing and exclude model loading. The app serves requests locally and does not use the LibriSpeech dataset. Press **Ctrl+C** in the terminal to stop it.

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload `speech_to_text.ipynb` via **File > Upload notebook**. The notebook contains its own code and report template.
2. Open **Runtime > Change runtime type** and choose a GPU under **Hardware accelerator** if one is available. The notebook also runs on CPU.
3. Choose **Runtime > Run all**. The notebook installs the dependencies, downloads LibriSpeech and the Whisper weights, and runs both models on 50 clips with seed 42. Change `SAMPLE_COUNT` in the configuration cell if you need a smaller test run. The audio archive is about 346 MB. A fresh Colab session may need to download it again because runtimes are temporary. [Colab FAQ](https://research.google.com/colaboratory/faq.html), [OpenSLR downloads](https://www.openslr.org/12/)
4. Download `speech_to_text_submission.zip` from the **Files** panel, or switch on `DOWNLOAD_ZIP` in the last cell and rerun it. The archive contains the CSVs, figures, and completed report. Include the notebook separately if your course requires code alongside the results.

### Transcribe your own audio

In the **Upload and transcribe your own audio** cell, enable `RUN_DEMO`, select `DEMO_MODEL`, and run just that cell. Upload one WAV, MP3, M4A, or FLAC file. It displays a playable audio preview, the English transcript, and the time taken. The demo is off by default so that **Run all** can finish unattended. For a local Jupyter session, set `LOCAL_AUDIO_PATH` to an existing audio file and enable `RUN_DEMO`.

## Run the LibriSpeech benchmark locally

Use Python 3.12 and install FFmpeg on your system. Verify that `ffmpeg -version` works in your terminal. On Windows, the Whisper documentation lists Chocolatey and Scoop commands for installing FFmpeg. For NVIDIA acceleration, follow PyTorch's installation selector to install a CUDA-enabled build in your virtual environment. [Whisper setup](https://github.com/openai/whisper#setup), [PyTorch installation selector](https://pytorch.org/get-started/locally/)

From the `speech-to-text` folder in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.transcription --samples 50 --seed 42
```

On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. The CLI reuses the local dataset cache under `data/`. Run `python -m src.transcription --help` to see how to override the cache and output paths. To run the notebook in a local Jupyter environment, select a kernel with these dependencies installed and ensure FFmpeg is on `PATH`.

## How it works

| Stage | Module | What happens |
| --- | --- | --- |
| Prepare the dataset | `src/dataset.py` | Download and extract LibriSpeech if needed, match audio filenames to transcripts, and select clips by seed. |
| Transcribe | `src/transcription.py` | Let Whisper decode audio with FFmpeg, convert it to log-Mel features, and generate English text with its Transformer encoder and decoder. |
| Interactive demo | `src/app.py` | Record or upload audio, transcribe with one or both cached Whisper models, and download the text. |
| Evaluate | `src/evaluation.py` | Normalize both transcripts, then count the edits needed to change the reference into the prediction. |
| Visualize | `src/visualization.py` | Save six PNG figures showing recognition errors and transcription time. |

**WER** divides the number of substitutions, deletions, and insertions by the number of reference words. In “the blue sky” → “the gray sky,” one of three words was substituted, so WER is 33.3%. **CER** counts edits at the character level, including spaces after normalization. Both rates are calculated across the paired recordings by summing counts before division. Lower WER and CER indicate closer matches to the reference. [JiWER metric documentation](https://jitsi.github.io/jiwer/reference/process/)

**Real-time factor** is the total transcription time divided by the total audio duration. A factor below 1 means transcription finished faster than playback. The reported timings include FFmpeg decoding and Whisper processing and exclude checkpoint loading and warm-up. The parameter count gives a measure of model size independent of the hardware used for timing.

## Output files

| Path | Contents |
| --- | --- |
| `results/transcriptions_tiny.csv`, `results/transcriptions_base.csv` | Reference, prediction, sample duration, inference time, per-clip metrics, error details, and a `paired` flag for each attempt. |
| `results/model_comparison.csv` | Accuracy, timing, parameter counts, and exact transcript rates for the shared successful clips. WER and CER are ratios. `perfect_pct` is a percentage. |
| `results/failed_recordings.csv` | Failed utterance IDs, model names, and error messages. |
| `results/figures/` | WER, CER, average latency, recording-level WER distribution, edit counts, and duration-versus-time PNGs. |
| `report/project_report.md` | Academic report template with the methodology and references. |
| `report/project_report_completed.md` | Report with measured results, figures, and observed examples. |
| `speech_to_text_submission.zip` | Packaged output from the benchmark. |

## Viva notes and limitations

- **What makes it a fair comparison?** Each checkpoint transcribes the same seeded clips with the same settings. Aggregate metrics use the recordings both models successfully transcribed.
- **What is a log-Mel spectrogram?** It shows how sound energy changes across time and frequency. Whisper's encoder analyzes it, and the decoder uses that information to predict the transcript one token at a time.
- **Why can a larger checkpoint be slower?** More parameters can mean more computation. Whether it improves WER enough to justify the extra time is a question the experiment measures.
- **What can you conclude?** The result describes this sample of English audiobooks on the reported hardware. Accuracy may differ for conversation or other recording conditions, and speed depends on the machine and software.
