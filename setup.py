"""One-time setup for a computer (or a cloud session). Safe to run again: it only fixes what is missing.

    python setup.py            install everything and run the self-test
    python setup.py --check    only report what is installed, change nothing

Ends with a line that starts with SETUP OK or SETUP FAILED, and exits non-zero on failure."""
import os
import subprocess
import sys
import tarfile
import traceback

import common as C

VENV = os.path.join(C.HOME, "venv")
VPY = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")


def say(msg):
    print(msg, flush=True)


def main():
    C.utf8_console()
    check_only = "--check" in sys.argv
    if sys.version_info < (3, 9):
        raise RuntimeError(f"Python 3.9 or newer is needed, this is {sys.version.split()[0]}")
    say(f"Tool folder: {C.TOOL_DIR}")
    say(f"Models and environment folder: {C.HOME}")

    if check_only:
        say("Python environment: " + ("found" if os.path.exists(VPY) else "MISSING"))
        miss = C.missing_models()
        say("Models: " + ("all found" if not miss else "MISSING " + ", ".join(os.path.basename(m) for m in miss)))
        if not os.path.exists(VPY) or miss:
            raise RuntimeError("setup has not been completed on this computer; run setup without --check")
        return

    if not os.path.exists(VPY):
        say("Creating the Python environment ...")
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    say("Installing libraries (a few minutes the first time) ...")
    subprocess.run([VPY, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r",
                    os.path.join(C.TOOL_DIR, "requirements.txt")], check=True)

    for url, dest, size, digest in C.DOWNLOADS:
        C.download(url, dest, size, digest, say)
    if not os.path.exists(C.SEG_MODEL):
        say("Unpacking the speaker model ...")
        with tarfile.open(os.path.join(C.SPK_DIR, "segmentation.tar.bz2")) as t:
            t.extractall(C.SPK_DIR)
    miss = C.missing_models()
    if miss:
        raise RuntimeError("files still missing after download: " + ", ".join(miss))

    say("Running the self-test ...")
    r = subprocess.run([VPY, os.path.join(C.TOOL_DIR, "selftest.py")])
    if r.returncode != 0:
        raise RuntimeError(f"the self-test failed with exit code {r.returncode}; the error is printed above")


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        if not isinstance(e, SystemExit):
            traceback.print_exc()
        print(f"SETUP FAILED: {e}", flush=True)
        sys.exit(1)
    print("SETUP OK", flush=True)
