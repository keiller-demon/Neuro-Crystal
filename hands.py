import time
import keyboard
import pydirectinput

pydirectinput.PAUSE = 0.02

def bind_killswitch(state):
    def stop_all():
        state["autopilot"] = False
        state["playing"] = False
        state["running"] = False
    keyboard.add_hotkey("f12", stop_all)

def _control_on(state):
    # Device/game control is opt-in (tray menu). Without it, tasks that
    # move the mouse/keys refuse to run -- typing YOUR text is still
    # allowed only when control is on, so nothing surprises you.
    return bool(state.get("control_enabled", False))

def execute_task(cmd, brain, state):
    """Run a `task ...` command. All device control requires
    state['control_enabled'] (tray: Game/device control ON/OFF).
    F12 always stops everything instantly."""
    state["autopilot"] = True
    try:
        t = (cmd or "").strip()
        low = t.lower()
        if low == "stop":
            try:
                from gameplay import stop_all_tasks
                msg = stop_all_tasks(state)
            except Exception:
                state["autopilot"] = False
                state["playing"] = False
                msg = "Stopped."
            return msg
        if not _control_on(state):
            return ("Device/game control is OFF. Turn it ON from my tray icon "
                    "(Game/device control: click to turn ON), then try again. "
                    "I will not touch your keyboard or mouse until you do.")
        if low.startswith("play"):
            parts = low.split()
            try:
                secs = int(parts[1]) if len(parts) > 1 else 30
            except ValueError:
                secs = 30
            from gameplay import play_visible_game
            state["playing"] = True
            return play_visible_game(secs, state, brain=brain)
        if low.startswith("type "):
            time.sleep(1.5)
            keyboard.write(t[5:], delay=0.03)
            return "Typed your text."
        elif low.startswith("ai_type "):
            reply = brain.generate(t[8:], state=state)
            time.sleep(1.5)
            keyboard.write(reply, delay=0.03)
            return "Typed my reply."
        elif low.startswith("farm ") or low.startswith("press "):
            from gameplay import press_key_loop
            parts = low.split()
            key = parts[1] if len(parts) > 1 else "e"
            try:
                secs = int(parts[2]) if len(parts) > 2 else 15
            except ValueError:
                secs = 15
            return press_key_loop(key, secs, state)
        elif low.startswith("click "):
            parts = low.split()
            if len(parts) < 3:
                return "Click needs coordinates: task click 800 450"
            try:
                x, y = int(parts[1]), int(parts[2])
            except ValueError:
                return "Click coordinates must be numbers."
            pydirectinput.click(x, y)
            return f"Clicked {x}, {y}."
        return ("Unknown task. Try: play 60 | press e 15 | type hello | "
                "ai_type hello | click 800 450 | stop")
    except Exception as e:
        return f"Task failed: {e}"
    finally:
        state["autopilot"] = False
        state["playing"] = False
