"""Draft-and-polish layer: use a small local LLM as NeuroCrystal's editor.

WHY: NeuroCrystal's byte brain drafts fluent-looking text but cannot
reason, so its answers to open questions are confident non-sequiturs.
Your 1.5B `neurocrystal-qwen` model (Ollama, or llama.cpp GGUF) is
perfect for the opposite job: take the brain's draft, check it against
the question, and rewrite it into a sensible answer -- or say "unsure"
and keep the honest draft. It is a *checker/cleaner*, not the brain.

PIPELINE (brain.generate):
    intent/awareness reply?  -> use as-is (already correct, no editor)
    otherwise:
        brain draft  ->  drafter.polish_draft(question, draft)
                          -> edited reply   (editor answered)
                          -> draft          (editor unsure/offline --
                                             falls back, never crashes)

The editor is OPTIONAL and fails safe: if Ollama/llama-server is off,
or the model is unloadable, NeuroCrystal behaves exactly as before.
It also respects a per-call timeout so a slow 1.5B cannot hang chat.

CONFIG (environment variables, set in the .bat launchers):
    NEUROCRYSTAL_DRAFTER=off|ollama|llamacpp   (default: auto/off)
    NEUROCRYSTAL_DRAFTER_MODEL=neurocrystal-qwen:latest  (Ollama name)
    LLAMA_SERVER_URL=http://localhost:8080     (for llamacpp mode)
    NEUROCRYSTAL_DRAFTER_TIMEOUT=20            (seconds, default 20)

HONEST LIMIT: the editor can only fix/compose from what a 1.5B knows.
It makes answers *on-topic and grammatical*; it does not give the byte
brain knowledge or reasoning. A 12B distillation (distill.py) is still
the way to improve the draft itself.
"""
import json
import os
import re
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLAMA_URL = os.environ.get("LLAMA_SERVER_URL", "http://localhost:8080")
DEFAULT_MODEL = os.environ.get("NEUROCRYSTAL_DRAFTER_MODEL", "neurocrystal-qwen:latest")
TIMEOUT = int(os.environ.get("NEUROCRYSTAL_DRAFTER_TIMEOUT", "20") or "20")

_SYSTEM = (
    "You are the editor for a tiny learning AI. The user asked a question and "
    "the AI produced a rough draft answer. Rewrite the draft into a correct, "
    "clear, helpful answer to the user's actual question. Keep it to 1-3 short "
    "sentences of simple, correct English. If the draft is completely unrelated "
    "to the question, answer the question yourself from general knowledge. "
    "Do not mention that you are editing. Output ONLY the final answer text."
)

_UNSURE = ("", "unsure", "unknown", "i don't know", "i do not know",
           "cannot answer", "can't answer", "no answer", "n/a")


def _mode():
    m = os.environ.get("NEUROCRYSTAL_DRAFTER", "").strip().lower()
    if m in ("off", "none", "0"):
        return "off"
    if m in ("ollama", "llamacpp", "llama"):
        return "llamacpp" if m.startswith("llama") else "ollama"
    return "auto"


def _ollama_ask(prompt, model):
    payload = json.dumps({
        "model": model, "stream": False,
        "messages": [{"role": "system", "content": _SYSTEM},
                     {"role": "user", "content": prompt}],
        "options": {"temperature": 0.3, "num_predict": 160},
    }).encode()
    req = urllib.request.Request(
        OLLAMA_URL.rstrip("/") + "/api/chat", data=payload,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = json.loads(r.read().decode())
    return (data.get("message") or {}).get("content", "")


def _llama_ask(prompt, model):
    payload = json.dumps({
        "messages": [{"role": "system", "content": _SYSTEM},
                     {"role": "user", "content": prompt}],
        "max_tokens": 160, "temperature": 0.3, "stream": False,
    }).encode()
    req = urllib.request.Request(
        LLAMA_URL.rstrip("/") + "/v1/chat/completions", data=payload,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = json.loads(r.read().decode())
    return data["choices"][0]["message"]["content"]


def _try_modes(prompt, model):
    """Return edited text or None. Auto = try Ollama, then llama.cpp."""
    mode = _mode()
    errors = []
    order = []
    if mode == "ollama":
        order = ["ollama"]
    elif mode == "llamacpp":
        order = ["llamacpp"]
    elif mode == "auto":
        order = ["ollama", "llamacpp"]
    for kind in order:
        try:
            out = _ollama_ask(prompt, model) if kind == "ollama" else _llama_ask(prompt, model)
            out = (out or "").strip()
            if out:
                return out
            errors.append(f"{kind}: empty reply")
        except Exception as e:
            errors.append(f"{kind}: {type(e).__name__}: {e}")
    return None


def _clean_reply(text):
    text = re.sub(r"\s+", " ", (text or "")).strip()
    # Strip common model chatter wrappers.
    text = re.sub(r"^(Answer|Reply|Final answer)\s*:\s*", "", text, flags=re.I)
    text = text.strip('"').strip()
    # Keep at most the first 3 sentences -- editors love to ramble.
    parts = [p for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    if len(parts) > 3:
        text = " ".join(parts[:3])
    return text.strip()


def polish_draft(question, draft, state=None):
    """Editor pass over a brain draft. Returns (text, used_editor_bool).

    Falls back to the draft unchanged whenever the editor is off,
    unreachable, unsure, or produces nothing usable -- so enabling
    this can never make answers worse than the current behaviour.
    """
    draft = (draft or "").strip()
    if not draft:
        return draft, False
    if _mode() == "off":
        return draft, False
    prompt = (f"User question: {question}\n"
              f"AI draft answer: {draft}\n"
              f"Write the final answer to the user's question.")
    try:
        edited = _try_modes(prompt, DEFAULT_MODEL)
    except Exception:
        return draft, False
    if not edited:
        return draft, False
    edited = _clean_reply(edited)
    if not edited or edited.lower().strip(".! ") in _UNSURE:
        return draft, False
    # Sanity: editor must not return the question parroted back, a URL,
    # or a wall of text. (Length cap keeps chat snappy.)
    if len(edited) > 600 or "http://" in edited or "https://" in edited:
        return draft, False
    if edited.lower() == (question or "").strip().lower():
        return draft, False
    return edited, True


def editor_status():
    """One-line diagnostic for tray stats / chat header."""
    mode = _mode()
    if mode == "off":
        return "draft-editor: OFF"
    return f"draft-editor: {mode} model={DEFAULT_MODEL} timeout={TIMEOUT}s"
