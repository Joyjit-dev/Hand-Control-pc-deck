"""Dictation: speak, and the words are typed into the focused window.

Always listening while the app runs. No hotkey. Uses Vosk for speech to text
and sounddevice for the microphone.

Install once:  pip install -r requirements-voice.txt
The small English model (about 40 MB) is downloaded on first use.

Say "John Send" (or any phrase in config "voice.send_words") to press Enter
and send the message. A thumbs up gesture mutes dictation, because it pauses
all control.
"""

from __future__ import annotations

import json
import threading
import zipfile
from pathlib import Path

DEFAULT_SEND_WORDS = ["zebra push"]

MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
SAMPLE_RATE = 16000


def split_send(text: str, send_words=DEFAULT_SEND_WORDS) -> tuple[str, bool]:
    """Return (text to type, True when a send phrase is at the end).

    'hello John send' -> ('hello', True)
    'John Send'       -> ('', True)
    'hello'           -> ('hello', False)
    """
    clean = " ".join(str(text).split())
    if not clean:
        return "", False
    low = clean.lower().strip(" .,!?")
    for phrase in send_words or []:
        phrase = " ".join(str(phrase).lower().split())
        if not phrase:
            continue
        if low == phrase:
            return "", True
        if low.endswith(" " + phrase):
            cut = len(clean) - len(phrase) - 1
            return clean[:cut].rstrip(" ,.;:"), True
    return clean, False


def ensure_voice_model(model_dir: str | Path | None = None) -> Path:
    """Return the Vosk model folder. Download and unzip it once if missing."""
    folder = Path(model_dir) if model_dir else Path("models") / MODEL_NAME
    if (folder / "am").is_dir() or (folder / "conf").is_dir() or (folder / "graph").is_dir():
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    print(f"[voice] downloading speech model to {folder} (one time, about 40 MB)")
    import urllib.request

    zip_path = folder.parent / f"{MODEL_NAME}.zip"
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=120) as response:
            zip_path.write_bytes(response.read())
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(folder.parent)
        zip_path.unlink(missing_ok=True)
    except Exception as exc:
        raise RuntimeError(
            "Cannot download the speech model.\n"
            f"  Download it yourself: {MODEL_URL}\n"
            f"  Unzip it into: {folder.parent}\n"
            "  Then start again."
            f"\n  Original error: {exc}"
        )
    return folder


class Dictator:
    """Hear speech on the microphone and type it into the focused window."""

    def __init__(
        self,
        backend,
        model_dir: str | Path | None = None,
        sample_rate: int = SAMPLE_RATE,
        send_words=None,
        min_confidence: float = 0.55,
        enabled_check=None,
        on_state=None,
        on_text=None,
    ):
        self.backend = backend
        self.model_dir = model_dir
        self.sample_rate = int(sample_rate)
        self.send_words = list(send_words or DEFAULT_SEND_WORDS)
        self.min_confidence = float(min_confidence)
        self.enabled_check = enabled_check
        self.on_state = on_state or (lambda state: None)
        self.on_text = on_text or (lambda text, sent: None)
        self.active = False
        self.last_text = ""
        self._typed = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = threading.Event()

    # -- control ------------------------------------------------------------
    def toggle(self) -> bool:
        if self.active or (self._thread and self._thread.is_alive()):
            self.stop()
        else:
            self.start()
        return self.active

    def start(self) -> None:
        """Listen in the background. Returns after the microphone is open."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._started.clear()
        self._thread = threading.Thread(target=self._run, name="dictation", daemon=True)
        self._thread.start()
        self._started.wait(timeout=20.0)

    def stop(self) -> None:
        self._stop.set()
        self._thread = None
        if self.active:
            self.active = False
            self.on_state("dictation off")

    def close(self) -> None:
        self.stop()

    # -- work ---------------------------------------------------------------
    def _run(self) -> None:
        try:
            import queue

            import sounddevice as sd
            import vosk

            model = vosk.Model(str(ensure_voice_model(self.model_dir)))
            recognizer = vosk.KaldiRecognizer(model, self.sample_rate)
            audio: queue.Queue = queue.Queue()

            def callback(indata, frames, time_info, status):
                audio.put(bytes(indata))

            with sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=int(self.sample_rate * 0.2),
                dtype="int16",
                channels=1,
                callback=callback,
            ):
                self.active = True
                self._started.set()
                self.on_state("listening - speak to type")
                while not self._stop.is_set():
                    try:
                        data = audio.get(timeout=0.3)
                    except queue.Empty:
                        continue
                    if recognizer.AcceptWaveform(data):
                        self._handle(self._text_of(recognizer.Result()), final=True)
                    else:
                        self._handle(self._text_of(recognizer.PartialResult()), final=False)
                self._handle(self._text_of(recognizer.FinalResult()), final=True)
        except Exception as exc:
            self.active = False
            self._started.set()
            self.on_state(f"dictation error: {exc}")
        finally:
            self.active = False

    def _text_of(self, raw: str) -> str:
        """Words from one Vosk result, or '' when the words are not clear."""
        try:
            data = json.loads(raw)
        except Exception:
            return ""
        text = " ".join(str(data.get("text") or data.get("partial") or "").split())
        if not text or self.min_confidence <= 0:
            return text
        words = data.get("result") or []
        if words:
            avg = sum(float(w.get("conf", 1.0)) for w in words) / len(words)
            if avg < self.min_confidence:
                return ""
        return text

    def _handle(self, text: str, final: bool = True) -> None:
        """Type new words as they come. Press Enter for a send phrase."""
        if self.enabled_check is not None and not self.enabled_check():
            self._typed = ""
            return
        body, send = split_send(text, self.send_words)
        if not final:
            # Hold back the last word while you speak: it often changes.
            body = body.rsplit(" ", 1)[0] if " " in body else ""
        self._type_new(body)
        if not final:
            return
        if send:
            if self._typed:
                self.backend.type_text(" ")
            self.backend.press("enter")
            self.last_text = self._typed
            self._typed = ""
            self.on_text("", True)
            return
        if self._typed:
            self.backend.type_text(" ")
            self.last_text = self._typed
            self.on_text(self._typed, False)
            self._typed = ""

    def _type_new(self, body: str) -> None:
        """Type the part of this phrase that is not on screen yet."""
        body = (body or "").strip()
        if not body:
            return
        if self._typed:
            if not body.startswith(self._typed):
                return  # speech changed an earlier word; do not repeat it
            rest = body[len(self._typed):]
            if not rest:
                return
            self.backend.type_text(rest)
            self._typed = body
            return
        self.backend.type_text(body)
        self._typed = body
