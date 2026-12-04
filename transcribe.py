"""Transcribe a Hebrew recording, with speaker labels.

    python transcribe.py RECORDING --out FOLDER [--glossary FILE] [--speakers N] [--no-speakers] [--name NAME]

RECORDING can be m4a, mp3, wav, mp4 or anything else with an audio track.
Writes into FOLDER:  NAME.md (the transcript), NAME.jsonl (segments), NAME.log (what happened),
NAME.progress.json (updated while running).

Exit codes: 0 done, 2 bad input or setup missing, 1 anything else. The last line printed starts
with DONE or FAILED. Nothing fails silently: every error goes to the screen and to the log."""
import argparse
import datetime
import json
import os
import sys
import time
import traceback

import common as C

RATE = 16000
LOG = None
T0 = time.time()


def say(msg):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    if LOG:
        LOG.write(line + "\n")
        LOG.flush()
        os.fsync(LOG.fileno())


class InputError(Exception):
    pass


def decode(path):
    """Decode any audio or video file to 16 kHz mono float32, with PyAV directly.
    (faster-whisper 1.2.1 cannot open a file path itself when av 19 is installed.)"""
    import av
    import numpy as np
    try:
        container = av.open(path)
    except Exception as e:
        raise InputError(f"cannot open the recording: {e}")
    with container:
        if not container.streams.audio:
            raise InputError("the file has no audio track")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        chunks = []
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1).copy())
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1).copy())
    if not chunks:
        raise InputError("no audio could be read from the file")
    audio = np.concatenate(chunks).astype(np.float32) / 32768.0
    if len(audio) < RATE:
        raise InputError(f"the recording is only {len(audio) / RATE:.1f} seconds long")
    if float(np.abs(audio).max()) < 0.002:
        raise InputError("the recording is silent")
    return audio


def read_glossary(path):
    if not os.path.exists(path):
        raise InputError(f"glossary file not found: {path}")
    terms = []
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if line and not line.startswith("#") and line not in terms:
            terms.append(line)
    return terms


def fit_glossary(terms, tokenizer, limit=150):
    """The model reads at most ~220 tokens of hints. Keep the first terms that fit and report the rest."""
    kept, used = [], 0
    for t in terms:
        n = len(tokenizer.encode(" " + t).ids) + 1
        if used + n > limit:
            break
        kept.append(t)
        used += n
    return kept, terms[len(kept):]


def diarize(audio, num_speakers):
    import sherpa_onnx
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=C.SEG_MODEL),
            num_threads=os.cpu_count() or 4),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=C.EMB_MODEL, num_threads=os.cpu_count() or 4),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=0.9),
        min_duration_on=0.3, min_duration_off=0.5)
    if not cfg.validate():
        raise RuntimeError("speaker model configuration is not valid")
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    state = {"t": 0.0}

    def progress(done, total):
        if time.time() - state["t"] > 30:
            state["t"] = time.time()
            say(f"  speakers: {100 * done // max(total, 1)}%")
        return 0

    result = sd.process(audio, callback=progress).sort_by_start_time()
    return [(r.start, r.end, r.speaker) for r in result]


def speaker_at(turns, start, end):
    best, best_ov = None, 0.0
    for s, e, spk in turns:
        if e <= start:
            continue
        if s >= end:
            break
        ov = min(e, end) - max(s, start)
        if ov > best_ov:
            best, best_ov = spk, ov
    return best


def stamp(sec):
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def build_paragraphs(segments, turns):
    """Group words into paragraphs: a new one when the speaker changes or after a long pause."""
    words = []
    for seg in segments:
        ws = seg.get("words") or [{"start": seg["start"], "end": seg["end"], "word": " " + seg["text"].strip()}]
        for w in ws:
            words.append((w["start"], w["end"], w["word"], speaker_at(turns, w["start"], w["end"]) if turns else None))
    # a word with no detected speaker takes the previous word's speaker
    last = None
    filled = []
    for s, e, w, spk in words:
        spk = last if spk is None else spk
        last = spk
        filled.append((s, e, w, spk))
    # undo one- or two-word flips between speakers
    for i in range(1, len(filled) - 1):
        j = i
        while j < len(filled) - 1 and filled[j][3] == filled[i][3]:
            j += 1
        if filled[i][3] != filled[i - 1][3] and j - i <= 2 and filled[j][3] == filled[i - 1][3]:
            for k in range(i, j):
                filled[k] = filled[k][:3] + (filled[i - 1][3],)
    paras = []
    for s, e, w, spk in filled:
        if paras and paras[-1]["speaker"] == spk and s - paras[-1]["end"] < 4 and e - paras[-1]["start"] < 90:
            paras[-1]["text"] += w
            paras[-1]["end"] = e
        else:
            paras.append({"start": s, "end": e, "speaker": spk, "text": w})
    for p in paras:
        p["text"] = " ".join(p["text"].split())
    return [p for p in paras if p["text"]]


def main():
    global LOG
    C.utf8_console()
    ap = argparse.ArgumentParser(description="Transcribe a Hebrew recording with speaker labels.")
    ap.add_argument("recording")
    ap.add_argument("--out", required=True, help="folder for the transcript")
    ap.add_argument("--glossary", help="text file, one term per line")
    ap.add_argument("--speakers", type=int, default=0, help="number of speakers if known (improves labels)")
    ap.add_argument("--no-speakers", action="store_true", help="skip speaker detection")
    ap.add_argument("--name", help="output file name without extension (default: the recording's name)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    name = a.name or os.path.splitext(os.path.basename(a.recording))[0]
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, name)
    LOG = open(base + ".log", "w", encoding="utf-8")
    progress_path = base + ".progress.json"

    def progress(**kw):
        kw["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
        kw["elapsed_sec"] = round(time.time() - T0)
        tmp = progress_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(kw, f, ensure_ascii=False)
        os.replace(tmp, progress_path)

    try:
        say(f"Recording: {os.path.abspath(a.recording)}")
        say(f"Output folder: {os.path.abspath(a.out)}")
        progress(stage="starting")
        if not os.path.isfile(a.recording):
            raise InputError(f"recording not found: {a.recording}")
        miss = C.missing_models()
        if miss:
            raise InputError("this computer is not set up yet (models missing). Run setup first. Missing: "
                             + ", ".join(os.path.basename(m) for m in miss))
        terms = read_glossary(a.glossary) if a.glossary else []

        import faster_whisper
        import av
        say(f"faster-whisper {faster_whisper.__version__}, av {av.__version__}, python {sys.version.split()[0]}")

        say("Reading the recording ...")
        progress(stage="reading")
        audio = decode(a.recording)
        total = len(audio) / RATE
        say(f"Recording length: {stamp(total)}")

        say("Loading the model ...")
        progress(stage="loading model", audio_sec=round(total))
        threads = a.threads or os.cpu_count() or 4
        model = faster_whisper.WhisperModel(C.WHISPER_DIR, device="cpu", compute_type="int8", cpu_threads=threads)
        pipe = faster_whisper.BatchedInferencePipeline(model=model)

        hot = None
        if terms:
            kept, dropped = fit_glossary(terms, model.hf_tokenizer)
            hot = ", ".join(kept)
            say(f"Glossary: using {len(kept)} terms" + (f", {len(dropped)} did not fit and were left out: "
                                                        + ", ".join(dropped) if dropped else ""))

        def run(hotwords):
            segs, _ = pipe.transcribe(audio, language="he", batch_size=8 if threads >= 8 else 4, vad_filter=True,
                                      vad_parameters=dict(min_silence_duration_ms=500), word_timestamps=True,
                                      condition_on_previous_text=False, hotwords=hotwords)
            out, last = [], 0.0
            for s in segs:
                out.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(),
                            "words": [{"start": round(w.start, 2), "end": round(w.end, 2), "word": w.word}
                                      for w in (s.words or [])]})
                progress(stage="transcribing", audio_sec=round(total), done_sec=round(s.end),
                         percent=round(100 * s.end / total))
                if time.time() - last > 20:
                    last = time.time()
                    say(f"  transcribed {stamp(s.end)} of {stamp(total)} ({100 * s.end / total:.0f}%)")
            return out

        say("Transcribing ...")
        t1 = time.time()
        glossary_note = ""
        try:
            segments = run(hot)
        except Exception:
            if not hot:
                raise
            say("The run with the glossary failed. Error:\n" + traceback.format_exc())
            say("Transcribing again without the glossary ...")
            glossary_note = "glossary was NOT used (the run with it failed, see log)"
            segments = run(None)
        if not segments:
            raise RuntimeError("the model returned no text; the recording may contain no speech")
        say(f"Transcription took {stamp(time.time() - t1)}")
        with open(base + ".jsonl", "w", encoding="utf-8") as f:
            for s in segments:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        del pipe, model

        turns, speaker_note = [], ""
        if a.no_speakers:
            speaker_note = "speaker detection was skipped"
        else:
            say("Detecting speakers ...")
            progress(stage="detecting speakers", audio_sec=round(total), percent=100)
            try:
                t2 = time.time()
                turns = diarize(audio, a.speakers)
                say(f"Found {len(set(t[2] for t in turns))} speakers in {stamp(time.time() - t2)}")
            except Exception:
                say("Speaker detection failed, the transcript is saved without speaker labels. Error:\n"
                    + traceback.format_exc())
                speaker_note = "speaker detection FAILED (see log); transcript has no speaker labels"

        paras = build_paragraphs(segments, turns)
        order = []
        for p in paras:
            if p["speaker"] is not None and p["speaker"] not in order:
                order.append(p["speaker"])
        with open(base + ".md", "w", encoding="utf-8") as f:
            f.write(f"# תמלול: {name}\n\n")
            f.write(f"- קובץ: {os.path.basename(a.recording)}\n- אורך: {stamp(total)}\n"
                    f"- תומלל: {datetime.date.today().isoformat()}\n")
            if order:
                f.write(f"- דוברים שזוהו אוטומטית: {len(order)}\n")
            f.write("- תמלול אוטומטי, לא נבדק מול ההקלטה\n\n")
            for p in paras:
                who = f"דובר {order.index(p['speaker']) + 1}" if p["speaker"] is not None else ""
                f.write(f"**[{stamp(p['start'])}] {who}**".replace(" **", "**") + "\n\n" + p["text"] + "\n\n")
        notes = [n for n in (glossary_note, speaker_note) if n]
        progress(stage="done", audio_sec=round(total), percent=100, speakers=len(order), notes=notes,
                 transcript=os.path.abspath(base + ".md"))
        for n in notes:
            say("NOTE: " + n)
        say(f"DONE in {stamp(time.time() - T0)}: {os.path.abspath(base + '.md')}")
        return 0
    except InputError as e:
        say(f"FAILED: {e}")
        progress(stage="failed", error=str(e))
        return 2
    except BaseException as e:
        say("FAILED: " + (f"{type(e).__name__}: {e}" if not isinstance(e, KeyboardInterrupt) else "stopped by the user"))
        say(traceback.format_exc())
        progress(stage="failed", error=f"{type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
