# draft-transcribe

Hebrew transcription with speaker labels: the scripts are in this repository and the model files are in its Release, so that transcription can run from any machine or cloud session.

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

## התקנה, פעם אחת בכל מחשב

צריך Python 3.9 ומעלה. בחלונות:

```
setup.bat
```

בכל מערכת אחרת:

```
python3 setup.py
```

ההתקנה יוצרת סביבת פייתון בתיקייה `venv`, מורידה את המודלים לתיקייה `models` (כ-1.7 ג'יגה), ומריצה בדיקה עצמית. היא מסתיימת בשורה `SETUP OK` או `SETUP FAILED` עם הסיבה. אפשר להריץ אותה שוב בכל זמן, היא משלימה רק את מה שחסר.

כדי לשמור את הסביבה והמודלים בתיקייה אחרת, מגדירים את משתנה הסביבה `DRAFT_TRANSCRIBE_HOME`.

## תמלול

```
transcribe.bat "C:\path\recording.m4a" --out "C:\path\output folder" --glossary glossaries\client.txt --speakers 2
```

או `venv/bin/python transcribe.py ...` במערכות אחרות.

- ההקלטה: m4a, mp3, wav, mp4 או כל קובץ עם ערוץ שמע.
- `--out`: התיקייה שבה יישמר התמלול.
- `--glossary`: רשות. קובץ טקסט עם מונח בכל שורה (שמות ומונחים שהמודל עלול לטעות בהם). נכנסים בערך 40 מונחים, והיומן מציין אילו לא נכנסו.
- `--speakers N`: רשות. מספר הדוברים, אם ידוע. משפר מאוד את סימון הדוברים.
- `--no-speakers`: לדלג על זיהוי דוברים.
- `--name`: שם לקובצי הפלט (ברירת המחדל היא שם ההקלטה).

בתיקיית הפלט נוצרים:

| קובץ | מה יש בו |
|---|---|
| `NAME.md` | התמלול, עם חותמות זמן ו"דובר 1", "דובר 2" |
| `NAME.jsonl` | המקטעים והמילים עם זמנים |
| `NAME.log` | יומן הריצה, נכתב מהשורה הראשונה |
| `NAME.progress.json` | השלב והאחוזים, מתעדכן תוך כדי ריצה |

השורה האחרונה בפלט מתחילה ב-`DONE` או ב-`FAILED`. קוד היציאה הוא 0 בהצלחה, 2 כשהקלט לא תקין או שההתקנה חסרה, ו-1 בכל כישלון אחר.

## מה לא שומרים כאן

המאגר ציבורי. לא מעלים אליו הקלטות, תמלולים או מילוני מונחים של לקוחות.

## Other components

- Transcription engine: [faster-whisper](https://github.com/SYSTRAN/faster-whisper), MIT license.
- Speaker detection: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0), with the pyannote segmentation 3.0 model (MIT) and a speaker embedding model from the sherpa-onnx releases. Both are downloaded by `setup.py` and are not stored here.
