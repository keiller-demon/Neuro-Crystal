import time, hashlib
import numpy as np
import mss
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

try:
    from awareness import update as awareness_update, init_state as awareness_init
except Exception:  # awareness is optional; watching still works without it
    awareness_update = None
    awareness_init = None

try:
    from ocr_filter import filter_ocr_lines
except Exception:  # fall back to unfiltered OCR lines
    filter_ocr_lines = None

def _conf_ok(c):
    try:
        return float(c) > 0.65
    except Exception:
        return True


def screen_watch_loop(brain, state):
    try:
        ocr = RapidOCR()
    except Exception:
        return  # OCR unavailable: don't crash the whole app
    last_hash, last_text = None, ""
    if awareness_init:
        try:
            awareness_init(state)
        except Exception:
            pass
    try:
        sct = mss.mss()
    except Exception:
        return
    with sct:
        if len(sct.monitors) < 2:
            return  # headless / no display
        monitor = sct.monitors[1]
        while state["running"]:
            time.sleep(1.0)
            if state["autopilot"] or not state.get("watching", True):
                continue
            # Refresh window/app even when the frame didn't change, so
            # "what am I doing?" is current even on a static screen.
            if awareness_update:
                try:
                    awareness_update(state)
                except Exception:
                    pass
            try:
                raw = sct.grab(monitor)
                img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                frame_hash = hashlib.md5(img.resize((64, 36)).tobytes()).digest()
                if frame_hash == last_hash:
                    continue
                last_hash = frame_hash
                small = np.array(img.resize((max(1, img.width // 2), max(1, img.height // 2))))
                res, _ = ocr(small)
                if not res:
                    continue
                # Learn the MAIN text, not the UI: menus, buttons and the
                # taskbar are filtered out by ocr_filter.py; awareness
                # still sees a snippet of the full screen text.
                if filter_ocr_lines is not None:
                    text, full_text = filter_ocr_lines(res, small.shape[1], small.shape[0])
                else:
                    full_text = "\n".join(
                        line[1] for line in res
                        if (len(line) < 3 or _conf_ok(line[2])))
                    text = full_text
                if any(s in text.lower() for s in ["password", "api_key", "secret", "token="]):
                    continue
                if text and text != last_text:
                    changed = text != last_text
                    last_text = text
                    if awareness_update:
                        try:
                            awareness_update(state, full_text)
                        except Exception:
                            pass
                    if changed:
                        brain.learn_text(text)
            except Exception:
                continue
