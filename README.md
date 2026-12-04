# draft-transcribe

Hebrew speech-to-text model files, stored here so that transcription can run from any machine or cloud session.

This repository contains no recordings, transcripts or client material.

## What is in the release

Release `v1` holds an unmodified copy of the ivrit.ai model `ivrit-ai/whisper-large-v3-turbo-ct2` (faster-whisper / CTranslate2 format):

- `model.bin`
- `config.json`
- `preprocessor_config.json`
- `tokenizer.json`
- `vocabulary.json`

SHA-256 of `model.bin`: `db2a2265aa012c16c7db9edda3d699c99f984efdd3f2e22a72a8ce7e9720f3a2`

## Credits and license

- The model was created by **ivrit.ai** and is published at https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2 under the **Apache License 2.0**. Training data includes the ivrit-ai/crowd-transcribe-v5 dataset.
- It is based on **Whisper large-v3-turbo by OpenAI** (https://huggingface.co/openai/whisper-large-v3-turbo).

The files are redistributed here unchanged. All rights in the model belong to its authors; this repository only mirrors it. A copy of the Apache License 2.0 is in the `LICENSE` file.

## Usage

```python
from faster_whisper import WhisperModel
model = WhisperModel("path/to/downloaded/files", device="cpu", compute_type="int8")
segments, _ = model.transcribe(audio_array, language="he")
```
