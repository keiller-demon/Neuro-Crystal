import json, queue, threading
import pyttsx3
import sounddevice as sd
from vosk import Model, KaldiRecognizer, SetLogLevel
import keyboard

from hands import execute_task

SetLogLevel(-1)
vosk_model = None
_model_ready = threading.Event()

def _init_model():
    global vosk_model
    try:
        vosk_model = Model(model_name="vosk-model-small-en-us-0.15")
    except Exception:
        vosk_model = None
    _model_ready.set()

threading.Thread(target=_init_model, daemon=True).start()

def speak_async(text):
    if not text:
        return
    def _run():
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()

def listen_and_respond(brain, state):
    # BUG FIX: vosk_model is None both while loading AND on load failure;
    # say which, and don't race the loader thread.
    if vosk_model is None:
        if not _model_ready.is_set():
            speak_async("Offline voice model still loading. Try again in a moment.")
        else:
            speak_async("Voice model is not available. Please check that the vosk model folder is installed.")
        return
    def _listen():
        q = queue.Queue()
        rec = KaldiRecognizer(vosk_model, 16000)
        speak_async("Listening")
        heard = ""
        try:
            with sd.RawInputStream(samplerate=16000, blocksize=4000, dtype="int16", channels=1,
                                   callback=lambda indata, f, t, s: q.put(bytes(indata))):
                for _ in range(24):
                    if not state["running"]:
                        return
                    # BUG FIX: q.get() could block forever if the mic dies.
                    try:
                        data = q.get(timeout=5)
                    except queue.Empty:
                        break
                    if rec.AcceptWaveform(data):
                        break
                heard = json.loads(rec.FinalResult()).get("text", "").strip()
        except Exception:
            speak_async("Mic error")
            return
        if not heard:
            speak_async("Did not catch that. Please try again.")
        elif heard.startswith("task "):
            speak_async("Starting task")
            result = execute_task(heard[5:], brain, state)
            if result:
                speak_async(result)
        else:
            brain.learn_text(heard)
            reply = brain.generate(heard, state=state)
            speak_async(reply)
    threading.Thread(target=_listen, daemon=True).start()

def bind_voice_hotkey(brain, state):
    keyboard.add_hotkey("f9", lambda: listen_and_respond(brain, state))
