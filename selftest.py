"""Checks that this computer can transcribe: writes a 12-second m4a, reads it back (the step that
used to fail silently), loads the Hebrew model, runs it, and loads the speaker models.
Prints SELFTEST OK or raises."""
import os
import sys
import tempfile

import numpy as np

import common as C
import transcribe as T


def main():
    C.utf8_console()
    import av
    import faster_whisper
    tmp = os.path.join(tempfile.mkdtemp(prefix="draft-transcribe-"), "selftest.m4a")
    t = np.arange(12 * T.RATE) / T.RATE
    pcm = (0.2 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2 * 32767).astype(np.int16)
    with av.open(tmp, "w") as out:
        st = out.add_stream("aac", rate=T.RATE)
        for i in range(0, len(pcm), 1024):
            fr = av.AudioFrame.from_ndarray(pcm[i:i + 1024].reshape(1, -1), format="s16", layout="mono")
            fr.sample_rate = T.RATE
            fr.pts = i
            for p in st.encode(fr):
                out.mux(p)
        for p in st.encode(None):
            out.mux(p)
    audio = T.decode(tmp)
    assert 11 < len(audio) / T.RATE < 13, f"m4a read back with the wrong length: {len(audio) / T.RATE:.1f}s"
    print("1/3 m4a file written and read back", flush=True)
    model = faster_whisper.WhisperModel(C.WHISPER_DIR, device="cpu", compute_type="int8")
    pipe = faster_whisper.BatchedInferencePipeline(model=model)
    kept, _ = T.fit_glossary(["מיקרוקופי"], model.hf_tokenizer)
    segs, _ = pipe.transcribe(audio, language="he", batch_size=2, vad_filter=False, word_timestamps=True,
                              condition_on_previous_text=False, hotwords=", ".join(kept))
    list(segs)
    print("2/3 Hebrew model loaded and ran, with a glossary", flush=True)
    T.diarize(audio, 0)
    print("3/3 speaker models loaded and ran", flush=True)
    print("SELFTEST OK", flush=True)


if __name__ == "__main__":
    main()
