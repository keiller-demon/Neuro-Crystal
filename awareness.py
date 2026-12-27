"""Live awareness for NeuroCrystal.

The brain is a byte-pattern model, so it cannot answer "what am I
doing right now?" from memory alone. But the app already watches
your screen in the background. This module remembers what eyes.py
has seen recently -- the front window title, its app/process, the
last readable screen text, and when each happened -- so questions
like "what am I doing?", "what am I watching?", "what app am I in?"
and "what does my screen say?" can be answered from *live facts*.

Privacy: everything here stays in memory in `state["awareness"]`
(and the secret-word filter in eyes.py still applies). Nothing is
logged or sent anywhere.

Windows-only bits (foreground window) are guarded and degrade
gracefully on other systems.
"""
import time

try:
    import ctypes
except Exception:  # pragma: no cover
    ctypes = None


def now():
    return time.time()


def _foreground_window():
    """(title, process_name) of the currently focused window, or ('', '')."""
    if ctypes is None or not hasattr(ctypes, "windll"):
        return "", ""
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return "", ""
        length = user32.GetWindowTextLengthW(hwnd)
        title = ctypes.create_unicode_buffer(max(length + 1, 1))
        user32.GetWindowTextW(hwnd, title, length + 1)
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        process = ""
        if pid.value:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
            if handle:
                try:
                    size = ctypes.c_ulong(260)
                    buf = ctypes.create_unicode_buffer(260)
                    if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                        process = buf.value.rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
                finally:
                    kernel32.CloseHandle(handle)
        return title.value.strip(), process
    except Exception:
        return "", ""


def init_state(state):
    """Add the awareness dict if the caller hasn't already."""
    state.setdefault("control_enabled", False)  # device/game control: OFF until user turns ON
    state.setdefault("playing", False)
    state.setdefault("awareness", {
        "window_title": "",
        "app": "",
        "screen_text": "",
        "seen_at": 0.0,
        "watching_started_at": now(),
        "heard_text": "",
        "heard_at": 0.0,
    })
    return state["awareness"]


def update(state, screen_text=""):
    """Called by eyes.py each frame it reads new text (and periodically
    even without new text) so the window/app are current."""
    aw = init_state(state)
    title, app = _foreground_window()
    if title:
        aw["window_title"] = title
    if app:
        aw["app"] = app
    if screen_text:
        aw["screen_text"] = screen_text.strip()
        aw["seen_at"] = now()
    return aw


def _pretty_app(app):
    name = (app or "").lower()
    table = [
        ("robloxplayerbeta", "playing Roblox"),
        ("roblox", "playing Roblox"),
        ("brave", "using the Brave browser"),
        ("chrome", "using the Chrome browser"),
        ("firefox", "using Firefox"),
        ("msedge", "using the Edge browser"),
        ("discord", "using Discord"),
        ("steam", "using Steam"),
        ("code", "coding in Visual Studio Code"),
        ("powerpnt", "making a presentation in PowerPoint"),
        ("winword", "writing in Microsoft Word"),
        ("excel", "working in a spreadsheet in Excel"),
        ("notepad", "typing in Notepad"),
        ("spotify", "listening to music on Spotify"),
        ("vlc", "watching a video in VLC"),
    ]
    for key, friendly in table:
        if key in name:
            return friendly
    if "player" in name or "game" in name:
        return "playing a game"
    return None


def _snippet(text, limit=140):
    text = " ".join((text or "").split())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "..."
    return text


def describe_activity(state, prompt=""):
    """Answer 'what am I doing?' style questions from live awareness.
    Returns None if we have nothing useful yet."""
    aw = state.get("awareness") if isinstance(state, dict) else None
    low = (prompt or "").lower()
    asked_seeing = any(w in low for w in ("see", "seeing", "seen", "look", "looking", "show"))
    asked_hearing = any(w in low for w in ("hear", "listen", "podcast", "audio", "sound", "saying"))
    asked_screen = asked_seeing or any(w in low for w in
                       ("screen", "watching", "reading", "window", "open",
                        "display", "doing"))
    if not aw or (not aw.get("window_title") and not aw.get("app")
                  and not aw.get("screen_text") and not aw.get("heard_text")
                  and aw.get("audio_state") != "silent"):
        return None

    app_friendly = _pretty_app(aw.get("app", ""))
    title = aw.get("window_title", "")
    snippet = _snippet(aw.get("screen_text", ""))
    fresh = aw.get("seen_at", 0) and (now() - aw["seen_at"]) < 600

    heard = _snippet(aw.get("heard_text", ""), limit=120)
    heard_fresh = heard and aw.get("heard_at") and (now() - aw["heard_at"]) < 900
    audio_state = aw.get("audio_state", "")  # hearing | silent | off | ""
    # Honest silence: a muted/paused video IS digital silence after the
    # Windows volume stage -- say so instead of repeating stale audio
    # or (worse) inventing words. Only when recently silent.
    if asked_hearing and audio_state == "silent" and not heard_fresh:
        return ("I cannot hear anything right now -- the audio playing on your "
                "computer is silent. If a video is muted or your volume is at "
                "zero, I hear silence too. Unmute it or turn the volume up a "
                "little and I will hear the words again.")
    if asked_hearing and audio_state == "silent":
        # Was hearing a moment ago, now quiet: report last line + silence.
        return (f"The last words I heard were: {heard} "
                f"It is quiet right now -- if the video is muted, I hear silence.")
    # Hearing wins only for HEARING questions. "what are you seeing?"
    # contains "see" but never "hear" -- do not let podcasts hijack it.
    if asked_hearing and not asked_seeing and heard_fresh:
        return f"The audio playing on your computer sounds like this: {heard}"
    # Combined answer when BOTH are fresh and the question is general
    # (e.g. "what am i doing?"): seen app/window/text + heard line.
    if not asked_seeing and not asked_hearing and heard_fresh and snippet and fresh:
        bits = []
        if app_friendly:
            bits.append(f"you appear to be {app_friendly}")
        if title:
            bits.append(f"your window is titled {title}")
        bits.append(f"on your screen I can read: {snippet}")
        bits.append(f"and the audio sounds like: {heard}")
        return "Right now " + "; ".join(bits) + "."
    if asked_hearing and heard_fresh:
        return f"The audio playing on your computer sounds like this: {heard}"

    if asked_screen and snippet and fresh:
        base = f"On your screen I can read: {snippet}"
        if title:
            base += f" That is in the window titled {title}."
        return base

    if app_friendly and title:
        return f"Right now you appear to be {app_friendly}. Your window is titled {title}."
    if app_friendly:
        return f"Right now you appear to be {app_friendly}."
    if title:
        return f"Right now your front window is titled {title}. I can also read text from your screen if you ask me what it says."
    if snippet and fresh:
        return f"Right now the text on your screen says: {snippet}"
    return None


def what_am_i_doing(state):
    """Short answer used for bare 'what am i doing?' questions."""
    ans = describe_activity(state, "what am i doing")
    if ans:
        return ans
    return ("You are talking with me right now. I am watching your screen in the "
            "background, so leave me running for a few seconds while your screen "
            "is visible, then ask me again and I can tell you what I see.")
