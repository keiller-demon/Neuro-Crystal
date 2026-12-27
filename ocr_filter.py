"""Filter OCR results down to the *main* text on screen.

Problem it fixes: eyes.py used to feed EVERY recognised line to the
brain -- menus, buttons, hotbars and taskbar text included -- so the
AI mostly learned UI junk ("Play Join Create Avatar Shop Settings")
instead of the actual words you are reading/watching.

Strategy (pure Python, no OCR/numpy needed, so it is easy to test):
  * Drop the top strip (title/menu bars) and bottom strip (taskbar /
    hotbar) unless the text there is unusually large.
  * Drop known UI words when they appear as short standalone lines.
  * Prefer larger text: lines at least ~80% as tall as the biggest
    lines are "main text"; tiny lines are only kept if little else
    was found.
  * Read in reading order (top-to-bottom, then left-to-right).
Returns (main_text, cleaned_full_text). Caller learns main_text and
may still show cleaned_full_text in awareness/snippet answers.
"""
import re

# Short lines that are almost always buttons/menus, not content.
_UI_SHORT = {
    "play", "join", "create", "shop", "settings", "menu", "home",
    "search", "friends", "friend", "chat", "exit", "quit", "back",
    "next", "previous", "cancel", "ok", "okay", "yes", "no", "login",
    "log in", "sign in", "sign up", "profile", "store", "inventory",
    "backpack", "avatar", "avatars", "items", "item", "buy", "free",
    "robux", "vbucks", "download", "upload", "share", "like",
    "subscribe", "follow", "more", "less", "close", "minimize",
    "maximize", "help", "options", "start", "pause", "resume",
    "restart", "level", "skip", "continue", "confirm", "delete",
    "edit", "save", "open", "file", "tools", "view", "window",
    "start", "type", "here", "enter", "password",
}


def _box_stats(box):
    """(x_min, y_min, x_max, y_max) from a RapidOCR polygon box."""
    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        return min(xs), min(ys), max(xs), max(ys)
    except Exception:
        return 0.0, 0.0, 0.0, 0.0


def _is_ui_line(text):
    t = re.sub(r"\s+", " ", text.strip().lower().strip(".,!?;:\"'()[]"))
    if not t:
        return True
    if t in _UI_SHORT:
        return True
    # "PLAY", "Join!", "Settings >" etc. after stripping a little noise
    t2 = re.sub(r"[^a-z ]", "", t).strip()
    if t2 in _UI_SHORT:
        return True
    return False


def filter_ocr_lines(res, img_w=0, img_h=0):
    """res: RapidOCR result rows [box, text, confidence].
    Returns (main_text, full_text)."""
    rows = []
    for line in res or []:
        try:
            box, text = line[0], str(line[1])
            conf = float(line[2]) if len(line) > 2 else 1.0
        except Exception:
            continue
        if conf <= 0.65 or not text.strip():
            continue
        x0, y0, x1, y1 = _box_stats(box)
        rows.append({
            "text": text.strip(),
            "h": max(y1 - y0, 0.0),
            "y": y0, "x": x0,
            "yc": (y0 + y1) / 2.0,
        })
    if not rows:
        return "", ""

    rows.sort(key=lambda r: (round(r["y"] / 10.0), r["x"]))
    full_text = "\n".join(r["text"] for r in rows)

    heights = sorted(r["h"] for r in rows if r["h"] > 0)
    median_h = heights[len(heights) // 2] if heights else 0.0
    max_h = heights[-1] if heights else 0.0

    main = []
    for r in rows:
        text = r["text"]
        # Strip zones: top menu/title bar and bottom taskbar/hotbar.
        in_top = img_h and r["yc"] < img_h * 0.07
        in_bottom = img_h and r["yc"] > img_h * 0.94
        big = max_h and r["h"] >= max_h * 0.9
        if (in_top or in_bottom) and not big:
            continue
        # Known UI buttons/menus.
        if _is_ui_line(text):
            continue
        # Pure numbers / single symbols are rarely content worth learning.
        if not any(c.isalpha() for c in text):
            continue
        # Tiny text compared with the main text: likely HUD/labels.
        if median_h and r["h"] and r["h"] < median_h * 0.55 and len(rows) > 6:
            continue
        main.append(text)

    main_text = "\n".join(main).strip()
    # If filtering kept almost nothing (e.g. a chat window), fall back to
    # the full text minus UI lines so we still learn *something* real.
    if len(main_text.split()) < 3:
        fallback = "\n".join(r["text"] for r in rows if not _is_ui_line(r["text"]))
        return fallback.strip(), full_text
    return main_text, full_text
