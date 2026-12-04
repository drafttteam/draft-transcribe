"""Shared paths and helpers. No machine-specific paths: everything is relative to this folder,
or to the folder named in the DRAFT_TRANSCRIBE_HOME environment variable."""
import hashlib
import os
import sys
import urllib.request

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get("DRAFT_TRANSCRIBE_HOME") or TOOL_DIR
MODELS = os.path.join(HOME, "models")
WHISPER_DIR = os.path.join(MODELS, "ivrit-turbo-ct2")
SPK_DIR = os.path.join(MODELS, "speakers")

REL = "https://github.com/drafttteam/draft-transcribe/releases/download/v1/"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"

# (url, local path, expected size in bytes or None, sha256 or None)
DOWNLOADS = [
    (REL + "config.json", os.path.join(WHISPER_DIR, "config.json"), None, None),
    (REL + "preprocessor_config.json", os.path.join(WHISPER_DIR, "preprocessor_config.json"), None, None),
    (REL + "tokenizer.json", os.path.join(WHISPER_DIR, "tokenizer.json"), None, None),
    (REL + "vocabulary.json", os.path.join(WHISPER_DIR, "vocabulary.json"), None, None),
    (REL + "model.bin", os.path.join(WHISPER_DIR, "model.bin"), 1617884968,
     "db2a2265aa012c16c7db9edda3d699c99f984efdd3f2e22a72a8ce7e9720f3a2"),
    (SHERPA + "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
     os.path.join(SPK_DIR, "segmentation.tar.bz2"), None, None),
    (SHERPA + "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
     os.path.join(SPK_DIR, "embedding.onnx"), None, None),
]
SEG_MODEL = os.path.join(SPK_DIR, "sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")
EMB_MODEL = os.path.join(SPK_DIR, "embedding.onnx")


def utf8_console():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size=None, digest=None, say=print):
    """Download url to dest unless a good copy is already there. Raises on any problem."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0 and (size is None or os.path.getsize(dest) == size):
        return False
    tmp = dest + ".part"
    say(f"Downloading {os.path.basename(dest)} ...")
    last = [0]

    def hook(blocks, bsize, total):
        done = blocks * bsize
        if total > 50_000_000 and done - last[0] > 200_000_000:
            last[0] = done
            say(f"  {done // 1_000_000} of {total // 1_000_000} MB")

    urllib.request.urlretrieve(url, tmp, hook)
    if size is not None and os.path.getsize(tmp) != size:
        raise RuntimeError(f"{os.path.basename(dest)}: downloaded {os.path.getsize(tmp)} bytes, expected {size}")
    if digest is not None and sha256(tmp) != digest:
        raise RuntimeError(f"{os.path.basename(dest)}: checksum does not match, the download is corrupt")
    os.replace(tmp, dest)
    return True


def missing_models():
    need = [WHISPER_DIR + "/model.bin", WHISPER_DIR + "/config.json", WHISPER_DIR + "/tokenizer.json",
            WHISPER_DIR + "/vocabulary.json", WHISPER_DIR + "/preprocessor_config.json", SEG_MODEL, EMB_MODEL]
    return [p for p in need if not os.path.exists(p)]
