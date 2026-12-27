"""Learn from audio playing on the PC (videos, podcasts, streams).

HOW IT WORKS (Windows): soundcard captures the default output
device (what you hear) -- system-audio loopback, not the mic.
Audio is recognised offline with Vosk and only confident, real
speech is fed to brain.learn_text().

WHY IT USED TO "HALLUCINATE":
  1. It recognised audio in fixed 4-second blocks, cutting words
     in half -- Vosk then guesses completions for fragments.
  2. It also learned *partial* (still-being-spoken) guesses.
  3. It accepted every decode, however unsure -- quiet/music/silence
     gets turned into invented words.
Fixed here by: a continuous recogniser fed small frames (real word
boundaries), learning ONLY final results, and dropping blocks with
low confidence or near-silence (RMS) instead of inventing words.

WHY IT CANNOT HEAR A MUTED VIDEO:
  Loopback captures the audio stream AFTER Windows volume/mute.
  Muted (or volume 0) == digital silence == nothing to recognise,
  exactly like covering a microphone. Unmute the video / turn the
  volume up a bit and it hears again. It now *tells* you "I hear
  silence" instead of silently learning nothing (or junk).

PRIVACY: captures system sounds on THIS machine, sends nothing
anywhere. Toggle it OFF from the tray menu when you want privacy.
"""
import json
import threading
import time

try:
    import soundcard as sc  # PySoundCarda
except Exception:
    sc = None

try:
    import numpy as np
    from vosk import KaldiRecognizer
except Exception:
    np = None
    KaldiRecognizer = None

SAMPLE_RATE = 16000
FRAME_SECONDS = 0.1          # feed recogniser continuously = real word boundaries
MIN_RMS = 0.004              # below this = (near-)silence/muted: skip, do not guess
MIN_CONFIDENCE = 0.55        # average word confidence needed to learn a line
MIN_WORDS = 4


def available():
    return sc is not None and np is not None and KaldiRecognizer is not None


def debug_info():
    return (f"soundcard={'yes' if sc is not None else 'MISSING'}, "
            f"numpy={'yes' if np is not None else 'MISSING'}, "
            f"vosk={'yes' if KaldiRecognizer is not None else 'MISSING'}")


def _confidence(result):
    """Mean word confidence of a Vosk final result (1.0 if no word data)."""
    words = result.get("result") or []
    if not words:
        return 1.0
    try:
        return sum(float(w.get("conf", 1.0)) for w in words) / len(words)
    except Exception:
        return 1.0


def _learn_if_confident(brain, state, result):
    text = (result.get("text") or "").strip()
    if len(text.split()) < MIN_WORDS:
        return False
    if _confidence(result) < MIN_CONFIDENCE:
        return False
    try:
        from awareness import init_state
        aw = init_state(state)
        aw["heard_text"] = text
        aw["heard_at"] = time.time()
        aw["audio_state"] = "hearing"
    except Exception:
        pass
    try:
        brain.learn_text(text)
    except Exception:
        pass
    return True


def _record_loop(brain, state, vosk_model):
    """Continuous loopback capture. Learns only final, confident
    utterances. Tracks silence so 'what are you hearing?' can answer
    honestly ('I hear silence...') instead of guessing."""
    rec = KaldiRecognizer(vosk_model, SAMPLE_RATE)
    try:
        rec.SetWords(True)  # need per-word conf for the gate above
    except Exception:
        pass
    try:
        speaker = sc.default_speaker()
        if speaker is None:
            return
        mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
    except Exception:
        return

    last_loud_at = time.time()
    frame = max(1, int(SAMPLE_RATE * FRAME_SECONDS))
    while state.get("running") and state.get("listening_pc"):
        try:
            with mic.recorder(samplerate=SAMPLE_RATE, channels=1) as recorder:
                while state.get("running") and state.get("listening_pc"):
                    data = recorder.record(numframes=frame)
                    if data is None or len(data) == 0:
                        continue
                    mono = data[:, 0] if data.ndim > 1 else data
                    rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
                    # Silence gate: muted video / volume 0 / pause =
                    # digital silence. Do NOT feed it to Vosk (it would
                    # invent words) -- just remember we heard silence.
                    if rms < MIN_RMS:
                        if time.time() - last_loud_at > 2.0:
                            try:
                                from awareness import init_state
                                aw = init_state(state)
                                aw["audio_state"] = "silent"
                                aw["silent_since"] = last_loud_at
                            except Exception:
                                pass
                        continue
                    last_loud_at = time.time()
                    try:
                        from awareness import init_state
                        init_state(state)["audio_state"] = "hearing"
                    except Exception:
                        pass
                    pcm = (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16)
                    if rec.AcceptWaveform(pcm.tobytes()):
                        # ONLY finals are learned -- never partials.
                        _learn_if_confident(brain, state, json.loads(rec.FinalResult()))
                        rec = KaldiRecognizer(vosk_model, SAMPLE_RATE)
                        try:
                            rec.SetWords(True)
                        except Exception:
                            pass
                        # NOTE: partials are deliberately ignored for
                        # learning (they caused most hallucinations).
        except Exception:
            time.sleep(3)  # device changed (headphones etc.): retry


def start_pc_listening(brain, state):
    """Start the background listener thread. Returns a message for the UI."""
    if not available():
        return ("I cannot listen to PC audio yet. " + debug_info() +
                ". Run 1_INSTALL_first.bat again (it installs soundcard), then restart me.")
    if state.get("listening_pc"):
        return "I am already listening to the audio playing on your computer."
    try:
        from voice import vosk_model
    except Exception:
        vosk_model = None
    if vosk_model is None:
        return ("I cannot listen yet because the offline voice model is still "
                "loading or is not installed. Try again in a moment.")
    state["listening_pc"] = True
    t = threading.Thread(target=_record_loop, args=(brain, state, vosk_model), daemon=True)
    t.start()
    state["pc_listen_thread"] = t
    return ("I am now listening to the audio playing on your computer, such as "
            "podcasts and videos. I will learn from the words people say. "
            "Note: I hear audio AFTER your volume, so a muted video sounds "
            "like silence to me -- unmute it and I will hear again. "
            "Turn it off from the tray menu when you want privacy.")


def stop_pc_listening(state):
    state["listening_pc"] = False
    try:
        from awareness import init_state
        init_state(state)["audio_state"] = "off"
    except Exception:
        pass
    return "I stopped listening to your computer audio."
