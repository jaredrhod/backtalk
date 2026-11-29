"""Remote audio: use the voice line from a phone or another computer on the
home network.

The ai-visualizer LAN gateway (lan.py over there) receives a recording from
the other device and drops it in <signals_dir>/.voice_remote/in. This module
transcribes it with the same whisper the microphone uses and feeds the text
into the normal typed-input queue, so it behaves exactly like a line typed
in the chat bar.

For the reply, the other device's voice page sends a heartbeat (it touches
.voice_remote/active every poll while its "speak here" box is ticked). While
that heartbeat is fresh, Mouth hands each finished sentence to publish()
instead of this computer's speakers, and the page plays the WAV files from
.voice_remote/out.
"""
import os
import threading
import time
import wave

import numpy as np

from backtalk.config import CFG
from backtalk.vlog import log

_DIR = os.path.join(CFG["signals_dir"], ".voice_remote")
_IN = os.path.join(_DIR, "in")
_OUT = os.path.join(_DIR, "out")
_ACTIVE = os.path.join(_DIR, "active")
_PHONE = os.path.join(_DIR, "last_phone")   # touched by the gateway on each phone line
_FRESH_S = 6.0          # the page polls every 0.7s, so this is generous
_KEEP_S = 300.0
_MAX_S = 60.0           # longest recording we will transcribe
_lock = threading.Lock()
_last_n = 0
_pc_t = 0.0


def mark_pc():
    """The PC microphone or talk key just produced a line: answer here."""
    global _pc_t
    _pc_t = time.time()


def routing() -> bool:
    """True while a remote page wants the voice (heartbeat is fresh) and the
    latest input came from it, not from this computer's microphone."""
    try:
        if time.time() - os.path.getmtime(_ACTIVE) >= _FRESH_S:
            return False
    except OSError:
        return False
    try:
        return os.path.getmtime(_PHONE) >= _pc_t
    except OSError:
        return _pc_t == 0.0


def publish(rate: int, pcm: np.ndarray):
    """Write one spoken chunk as a WAV the remote page will fetch."""
    global _last_n
    os.makedirs(_OUT, exist_ok=True)
    with _lock:
        _last_n = max(_last_n + 1, int(time.time() * 1000))
        name = f"{_last_n:015d}.wav"
    tmp = os.path.join(_OUT, name + ".part")
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())
    os.replace(tmp, os.path.join(_OUT, name))
    _prune(_OUT)


def _prune(folder: str):
    cutoff = time.time() - _KEEP_S
    try:
        for n in os.listdir(folder):
            p = os.path.join(folder, n)
            if os.path.getmtime(p) < cutoff:
                os.remove(p)
    except OSError:
        pass


def _read_wav(path: str) -> np.ndarray | None:
    """16-bit mono 16 kHz WAV -> int16 array. Anything else is refused,
    because the page always sends exactly that."""
    with wave.open(path, "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            return None
        frames = min(w.getnframes(), int(_MAX_S * 16000))
        return np.frombuffer(w.readframes(frames), dtype=np.int16)


def _loop(q):
    from backtalk import ears
    os.makedirs(_IN, exist_ok=True)
    while True:
        try:
            for name in sorted(os.listdir(_IN)):
                if not name.endswith(".wav"):
                    continue
                path = os.path.join(_IN, name)
                try:
                    pcm = _read_wav(path)
                finally:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                if pcm is None or len(pcm) < 4800:
                    continue
                text = ears.transcribe(pcm)
                if text:
                    print(f"[remote] {text}", flush=True)
                    q.put(text)
            _prune(_IN)
        except Exception as e:
            log(f"[remote] error: {e}")
        time.sleep(0.2)


def start(q):
    """Begin watching for remote recordings (daemon thread)."""
    threading.Thread(target=_loop, args=(q,), daemon=True).start()
