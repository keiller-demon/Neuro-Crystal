import os, time, ctypes, random, urllib.parse
from playwright.sync_api import sync_playwright

BRAVE_PATHS = [
    r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
    r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe"),
]

def find_brave():
    for path in BRAVE_PATHS:
        if os.path.exists(path):
            return path
    # Fall back to Playwright's bundled Chromium instead of silently dying.
    return None

class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

def get_idle_seconds():
    # BUG FIX: crashed on non-Windows / when windll unavailable.
    if not hasattr(ctypes, "windll"):
        return 9999.0
    try:
        lii = LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
        ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii))
        return (ctypes.windll.kernel32.GetTickCount() - lii.dwTime) / 1000.0
    except Exception:
        return 9999.0

def _wiki_url(topic):
    # BUG FIX: was f"https://wikipedia.org{topic}" -> "wikipedia.orgQuantum_computing"
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(topic.replace(" ", "_"))

def autonomous_browse_loop(brain, state):
    brave_exe = find_brave()
    while state["running"]:
        time.sleep(5)
        if get_idle_seconds() < 300 or state["autopilot"]:
            continue
        topic = brain.curiosity_queue.pop(0) if brain.curiosity_queue else random.choice(
            ["quantum computing", "game design mechanics", "neural networks", "astronomy"]
        )
        browser = None
        try:
            with sync_playwright() as p:
                kwargs = {"headless": True}
                if brave_exe:
                    kwargs["executable_path"] = brave_exe
                browser = p.chromium.launch(**kwargs)
                ctx = browser.new_context(accept_downloads=False)
                page = ctx.new_page()
                page.route("**/*", lambda r: r.abort() if r.request.resource_type in ["image", "media", "font", "stylesheet"] else r.continue_())
                page.goto(_wiki_url(topic), timeout=15000)
                for _ in range(3):
                    if not state["running"] or get_idle_seconds() < 10:
                        break
                    text = page.inner_text("body")[:4000]
                    brain.learn_text(text)
                    links = [a.get_attribute("href") for a in page.query_selector_all("a[href^='/wiki/']") if ":" not in (a.get_attribute("href") or "")]
                    links = [l for l in links if l and not l.startswith("/wiki/Special:")]
                    if not links:
                        break
                    page.goto("https://en.wikipedia.org" + random.choice(links[:15]), timeout=15000)
                    time.sleep(2)
                brain.save()
        except Exception:
            pass
        finally:
            try:
                if browser:
                    browser.close()
            except Exception:
                pass
