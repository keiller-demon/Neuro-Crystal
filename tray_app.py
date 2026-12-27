import time, threading, tkinter as tk
from tkinter import simpledialog, messagebox
from PIL import Image, ImageDraw
import pystray

from brain import NeuroCrystalBrain
from eyes import screen_watch_loop
from browser_bot import autonomous_browse_loop
from hands import bind_killswitch, execute_task
from voice import speak_async, listen_and_respond, bind_voice_hotkey

try:
    from hearing import available as hearing_available, start_pc_listening, stop_pc_listening
except Exception:
    hearing_available = None
    start_pc_listening = stop_pc_listening = None

try:
    from awareness import init_state as awareness_init
except Exception:
    awareness_init = None

state = {"running": True, "autopilot": False, "watching": True,
         "control_enabled": False, "playing": False}
if awareness_init:
    try:
        awareness_init(state)
    except Exception:
        pass
brain = NeuroCrystalBrain()
bind_killswitch(state)
bind_voice_hotkey(brain, state)

def create_icon():
    img = Image.new("RGB", (64, 64), (20, 24, 38))
    d = ImageDraw.Draw(img)
    d.ellipse((12, 12, 52, 52), fill=(0, 210, 255))
    return img

def open_chat(icon, item):
    def _popup():
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        msg = simpledialog.askstring("NeuroCrystal (F9=Voice | F12=Stop)", "Type or say 'task farm e 15':", parent=root)
        if msg:
            if msg.lower().startswith("task "):
                def _run_task():
                    result = execute_task(msg[5:], brain, state)
                    _popup_msg("NeuroCrystal task", result or "Done.")
                threading.Thread(target=_run_task, daemon=True).start()
            else:
                brain.learn_text(msg + "\n")
                reply = brain.generate(msg + "\n", state=state)
                speak_async(reply)
                messagebox.showinfo("NeuroCrystal Reply", reply, parent=root)
    threading.Thread(target=_popup, daemon=True).start()

def show_stats(icon, item):
    def _popup():
        b, g, tok = brain.stats()
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        aw = state.get("awareness", {}) if isinstance(state, dict) else {}
        extras = ""
        if aw.get("window_title"):
            extras += f"\nFront window: {aw['window_title']}"
        if aw.get("app"):
            extras += f"\nFront app: {aw['app']}"
        try:
            from drafter import editor_status
            extras += f"\n{editor_status()}"
        except Exception:
            pass
        messagebox.showinfo("Brain Growth Stats", f"Base Core: {b:,}\nGrown Params: {g:,}\nTotal Params: {b+g:,}\nTokens Read: {tok:,}\nCuriosity Queue: {len(brain.curiosity_queue)} topics{extras}", parent=root)
    threading.Thread(target=_popup, daemon=True).start()

def autosave_loop():
    while state["running"]:
        time.sleep(600)
        if state["running"]:
            brain.save()

def quit_app(icon, item):
    state["running"] = False
    try:
        brain.save()
    except Exception:
        pass
    try:
        icon.stop()
    except Exception:
        pass

def _popup_msg(title, msg):
    def _run():
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        speak_async(msg)
        messagebox.showinfo(title, msg, parent=root)
    threading.Thread(target=_run, daemon=True).start()

def ask_what(icon, item):
    """ One-click 'what are you seeing?' -- no typing needed."""
    reply = brain.generate("what are you seeing?", state=state)
    _popup_msg("NeuroCrystal sees...", reply)

def ask_hearing(icon, item):
    """ One-click 'what are you hearing?'"""
    reply = brain.generate("what are you hearing?", state=state)
    _popup_msg("NeuroCrystal hears...", reply)

def listening_label(item):
    """ Tray menu text shows the CURRENT state, so you can see ON/OFF."""
    if state.get("listening_pc"):
        return "PC listening: ON  (click to turn OFF)"
    return "PC listening: OFF  (click to turn ON)"

def control_label(item):
    if state.get("control_enabled"):
        return "Game/device control: ON  (click to turn OFF)"
    return "Game/device control: OFF  (click to turn ON)"

def toggle_control(icon, item):
    def _popup():
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        if state.get("control_enabled"):
            state["control_enabled"] = False
            state["autopilot"] = False
            state["playing"] = False
            msg = ("Game/device control is OFF. I will not press keys, type, "
                   "or click. You can still chat with me.")
        else:
            state["control_enabled"] = True
            msg = ("Game/device control is ON. I can press allowed keys, type "
                   "tasks you give me, and play visible menu games for a "
                   "limited time. Press F12 anytime to stop everything, and "
                   "touching your mouse/keyboard pauses me.")
        speak_async(msg)
        messagebox.showinfo("NeuroCrystal", msg, parent=root)
    threading.Thread(target=_popup, daemon=True).start()

def stop_tasks_item(icon, item):
    try:
        from gameplay import stop_all_tasks
        msg = stop_all_tasks(state)
    except Exception:
        state["autopilot"] = False
        state["playing"] = False
        msg = "Stopped."
    _popup_msg("NeuroCrystal", msg)

def toggle_pc_listening(icon, item):
    def _popup():
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        if state.get("listening_pc"):
            msg = stop_pc_listening(state) if stop_pc_listening else "I stopped listening to your computer audio."
        else:
            if start_pc_listening is None:
                msg = ("The PC-listening code is missing. Make sure hearing.py is in the "
                       "same folder as tray_app.py, then restart me.")
            else:
                try:
                    msg = start_pc_listening(brain, state)
                except Exception as e:
                    msg = f"I could not start PC listening: {e}"
        speak_async(msg)
        messagebox.showinfo("NeuroCrystal", msg, parent=root)
    threading.Thread(target=_popup, daemon=True).start()

threading.Thread(target=screen_watch_loop, args=(brain, state), daemon=True).start()
threading.Thread(target=autonomous_browse_loop, args=(brain, state), daemon=True).start()
threading.Thread(target=autosave_loop, daemon=True).start()

# The menu is built from plain functions (never conditional), so these
# items ALWAYS appear. If you only see Voice/Text/Stats/Exit, you are
# running an OLD tray_app.py -- quit it (F12) and replace this file.
menu = pystray.Menu(
    pystray.MenuItem("What are you seeing right now?", ask_what),
    pystray.MenuItem("What are you hearing right now?", ask_hearing),
    pystray.MenuItem(listening_label, toggle_pc_listening),
    pystray.MenuItem(control_label, toggle_control),
    pystray.MenuItem("Stop game/device tasks", stop_tasks_item),
    pystray.MenuItem("Voice Chat (or press F9)", lambda i, it: listen_and_respond(brain, state)),
    pystray.MenuItem("Text Chat / Assign Task", open_chat, default=True),
    pystray.MenuItem("Brain Stats (sees / hears)", show_stats),
    pystray.MenuItem("Save & Exit", quit_app)
)
pystray.Icon("NeuroCrystal", create_icon(), "NeuroCrystal AI (F9 Voice | F12 Stop)", menu).run()
