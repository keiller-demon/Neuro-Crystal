"""Simple, safe gameplay for NeuroCrystal.

WHAT THIS IS
------------
A deliberately small controller for *visible, text/menu-driven* games:
the AI reads the screen (awareness.py / ocr_filter.py), picks a safe
action (press a key, or type a word the screen shows), acts, and
repeats for a bounded time. It is NOT a pro gamer: it cannot aim in
FPS games, solve puzzles it has never seen, or understand 3D scenes.
It is good at: clicker/idle games, menu games, quiz/trivia prompts,
"press E to interact" loops, typing shown words, farming a key.

SAFETY (enforced in code, not just advice)
-------------------------------------------
* OFF by default. Must be turned ON by you in the tray menu.
* F12 killswitch stops everything instantly (hands.bind_killswitch).
* Every action is validated: single keys from an allow-list, words
  typed must come from text actually seen on screen (no free typing
  of arbitrary commands), max run time capped.
* It pauses the moment you touch mouse/keyboard (idle check), so you
  can always take back control -- same idea as browser_bot.
* Mouse moves are relative/small or to a *validated* screen point
  from OCR text; it never clicks menus like Delete/Quit/Password
  (blocked words), and never types passwords/secrets.
* No anti-cheat bypass, no aimbot, no injecting into other processes:
  it sends normal keystrokes/clicks only. Many online games forbid
  automation in their ToS -- use in single-player/offline games and
  at your own risk. I won't help evade bans/detection.

TASKS (via Text Chat / voice: prefix with "task ")
---------------------------------------------------
  task play 60            play visible game up to 60s (screen-text driven)
  task press e 15         press key e every ~0.4s for 15s  (= old "farm e 15")
  task farm e 15          same, kept for compatibility
  task type hello world   valuable: types text YOU gave (1.5s delay)
  task ai_type hello      types the brain/Qwen reply to a prompt
  task click 800 450      clicks exact screen coordinates (you measured)
  task stop               stops any running task immediately

Examples to try first (single-player, you watching):
  - Open a clicker/idle game, focus it, then:  task press space 10
  - A menu game showing words:               task play 30
"""
import time

try:
    import keyboard
    import pydirectinput
except Exception:  # headless/test environments
    keyboard = None
    pydirectinput = None

# Keys the AI is allowed to press on its own. Deliberately no F-keys
# (except none), no Alt/Win combos, no Delete/Backspace-as-weapon.
ALLOWED_KEYS = {
    "space", "enter", "e", "q", "r", "f", "w", "a", "s", "d",
    "up", "down", "left", "right", "tab", "esc",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
}
BLOCKED_WORDS = (
    "password", "delete", "remove all", "format", "uninstall",
    "quit game", "exit game", "log out", "sign out", "pay",
    "buy now", "purchase", "confirm delete", "api_key", "secret",
    "token=", "credit card",
)
MAX_PLAY_SECONDS = 600
MAX_PRESS_SECONDS = 600


def _safe_word(text):
    t = (text or "").strip().lower()
    if not t or len(t) > 24:
        return None
    if any(b in t for b in BLOCKED_WORDS):
        return None
    return t


def _user_active(grace_s=0.0):
    """True if the user moved mouse/typed very recently."""
    try:
        from browser_bot import get_idle_seconds
        return get_idle_seconds() < 1.0 + grace_s
    except Exception:
        return False


def press_key_loop(key, secs, state):
    """Press one allowed key repeatedly for `secs` (the old farm)."""
    if pydirectinput is None:
        return "I cannot press keys: pydirectinput is not available."
    key = (key or "e").lower().strip()
    if key not in ALLOWED_KEYS:
        return (f"I will not press '{key}' on my own. Allowed keys: "
                f"{', '.join(sorted(ALLOWED_KEYS))}.")
    secs = max(1, min(int(secs), MAX_PRESS_SECONDS))
    end = time.time() + secs
    while state.get("running") and state.get("autopilot") and time.time() < end:
        if _user_active():
            return f"Stopped pressing {key} because you took control."
        try:
            pydirectinput.press(key)
        except Exception:
            break
        time.sleep(0.4)
    return f"Finished pressing {key}."


def play_visible_game(secs, state, brain=None):
    """Screen-text-driven play: read awareness, act safely, repeat.

    Strategy (simple on purpose):
      1. If the screen shows a clear prompt word (e.g. a big word to
         type), type that single safe word.
      2. Else press Enter/Space to advance menus/dialogue.
      3. Else press E (interact) -- the most common game prompt.
    Stops on F12, user input, timeout, or when enabled=False.
    """
    if pydirectinput is None or keyboard is None:
        return "I cannot play: keyboard control (pydirectinput) is not available."
    secs = max(5, min(int(secs), MAX_PLAY_SECONDS))
    end = time.time() + secs
    steps = 0
    while state.get("running") and state.get("autopilot") and state.get("playing") and time.time() < end:
        if _user_active():
            return "Paused playing because you took control (mouse/keyboard)."
        aw = state.get("awareness", {}) if isinstance(state, dict) else {}
        screen = aw.get("screen_text", "") or ""
        # 1) Type a prominent safe word seen on screen (typing games/quizzes).
        word = _pick_typeable(screen)
        try:
            if word:
                keyboard.write(word, delay=0.05)
                steps += 1
                time.sleep(0.8)
                continue
            low = screen.lower()
            # 2) Common prompts, in a sensible order.
            if any(p in low for p in ("press enter", "press space", "click to continue", "continue")):
                pydirectinput.press("enter" if "enter" in low else "space")
            elif "press e" in low or "interact" in low:
                pydirectinput.press("e")
            else:
                # 3) Default gentle advance; E is safest for explore games.
                pydirectinput.press("e")
        except Exception:
            break
        steps += 1
        time.sleep(1.2)
    state["playing"] = False
    return f"Finished playing for now ({steps} actions)."


def _pick_typeable(screen_text):
    """Pick one safe, standalone word from screen text worth typing."""
    import re
    words = re.findall(r"[A-Za-z]{3,12}", screen_text or "")
    seen = []
    for w in words:
        lw = w.lower()
        if _safe_word(lw) and lw not in seen:
            seen.append(lw)
    if not seen:
        return None
    # Prefer a word that looks like a prompt (largest/earliest short word
    # is a decent heuristic for typing games); keep it deterministic.
    return seen[0]


def stop_all_tasks(state):
    state["autopilot"] = False
    state["playing"] = False
    return "Stopped. I will not touch your keyboard or mouse."
