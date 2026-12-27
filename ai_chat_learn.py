"""AI-to-AI learning: NeuroCrystal talks to local LLMs and learns.

This is different from distill.py:
  * distill.py   = teacher writes paragraphs, brain absorbs them (one-way)
  * this file    = a real back-and-forth CONVERSATION:
        1. NeuroCrystal asks a question (starter questions + words from
           its own curiosity queue + your --topic if given)
        2. The teacher AI answers in chat (it remembers the conversation)
        3. NeuroCrystal LEARNS that Q&A (cleaned) into its byte cells
        4. NeuroCrystal drafts its own reply, shows it to the teacher:
           "Is this right? If not, reply with only a corrected version."
        5. The teacher corrects it -- and NeuroCrystal learns the
           correction too. Then the conversation continues.

Teachers (use one, or BOTH -- they alternate turn by turn):
  --teacher ollama    your Ollama models (your neurocrystal-qwen 1.5B)
  --teacher llamacpp  your 12B GGUF via llama-server on port 8080
  --teacher both      whichever of the above answer (default)

Honest limits (same as distill.py): the byte brain can only absorb
WORD PATTERNS. Talking to smarter AIs makes its sentences fluent and
topical; it does not give it reasoning, understanding or a goals/plans
system. The conversation *script* here provides the questions and the
turn-taking -- that structure lives in this file, not in the brain.

Run it while the tray app is QUIT (F12) -- both would save the same
brain file. Saves/checkpoints as it goes, Ctrl+C is safe.
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    from brain import NeuroCrystalBrain  # noqa: E402
except Exception:
    NeuroCrystalBrain = None  # type: ignore
from grammar import clean_text, polish  # noqa: E402
import distill  # reuse: ensure_ollama_running, pick_teacher_model, probes

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLAMA_URL = os.environ.get("LLAMA_SERVER_URL", "http://localhost:8080")

STARTER_QUESTIONS = [
    "What happens when it rains?",
    "How do I make a cup of tea?",
    "Why is the sky blue?",
    "Can you explain what a computer is in simple words?",
    "How does a bicycle stay upright?",
    "What should I eat for a healthy breakfast?",
    "Why do we sleep?",
    "How do plants make food from sunlight?",
    "What is the moon and why does it shine?",
    "How do I learn a new word in English?",
    "What makes a good friend?",
    "How does rain turn into snow?",
    "Why do birds fly south in winter?",
    "What should I pack for a trip to the mountains?",
    "How does a fridge keep food cold?",
    "What is gravity, in simple words?",
    "How do I write a friendly letter?",
    "Why does the sea smell salty?",
    "What happens to food after we eat it?",
    "How can I stay safe on the internet?",
    "Tell me a short story about a cat and a mouse.",
    "What jobs do people do in a hospital?",
    "How does a clock tell the time?",
    "Why do we yawn?",
]

TOPIC_QUESTIONS = [
    "Explain {t} in simple words, in two or three sentences.",
    "What is an important fact about {t}?",
    "Give one helpful example about {t}.",
    "What should a beginner know first about {t}?",
]


def _sentence_clean(text, max_len=500):
    text = clean_text(text or "")
    return text[:max_len].strip()


# ---------------------------------------------------------------- teachers
class OllamaTeacher:
    name = "ollama"

    def __init__(self, model):
        self.model = model

    def ask(self, messages):
        payload = json.dumps({
            "model": self.model, "stream": False, "messages": messages,
            "options": {"temperature": 0.7, "num_predict": 240},
        }).encode()
        req = urllib.request.Request(
            OLLAMA_URL.rstrip("/") + "/api/chat", data=payload,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read().decode())
            return (data.get("message") or {}).get("content", "")
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="ignore")[:300]
            raise RuntimeError(f"Ollama HTTP {e.code} for '{self.model}': {body}") from e


class LlamaCppTeacher:
    name = "llamacpp"

    def ask(self, messages):
        payload = json.dumps({
            "messages": messages, "max_tokens": 240, "temperature": 0.7,
            "top_p": 0.95, "stream": False,
        }).encode()
        req = urllib.request.Request(
            LLAMA_URL.rstrip("/") + "/v1/chat/completions", data=payload,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.loads(r.read().decode())
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            raise RuntimeError(
                f"llama-server unreachable at {LLAMA_URL} ({type(e).__name__}). "
                "Start it in another window: llama-server -m <your.gguf> "
                "--port 8080 -c 4096") from e


def _probe_teacher(t):
    try:
        return bool((t.ask([{"role": "user", "content": "Say hello in one short sentence."}]) or "").strip())
    except Exception as e:
        print(f"  teacher {t.name}: unavailable ({str(e)[:140]})")
        return False


def build_teachers(which, model):
    """Return a list of working teachers. 'both' keeps whichever answer."""
    teachers = []
    if which in ("ollama", "both"):
        try:
            m = distill.pick_teacher_model(model if model else "neurocrystal-qwen")
            t = OllamaTeacher(m)
            if _probe_teacher(t):
                print(f"Teacher ready: Ollama '{m}'")
                teachers.append(t)
        except Exception as e:
            print(f"Ollama teacher not ready: {e}")
                # fall through to the other teacher if 'both'
    if which in ("llamacpp", "both"):
        t = LlamaCppTeacher()
        if _probe_teacher(t):
            print("Teacher ready: llama.cpp GGUF (your 12B, port 8080)")
            teachers.append(t)
        elif which == "llamacpp":
            print("llama.cpp teacher unavailable -- start 4a_START_llama_server.bat first.")
    return teachers


# ---------------------------------------------------------------- conversation
SYSTEM = ("You are chatting with a tiny learning AI that memorises word "
          "patterns from what you say. Answer in simple, correct English, "
          "in two or three short sentences.")


def _ask_teacher(t, messages, fallback_system=None):
    return _sentence_clean(t.ask(messages))


def run_conversations(brain, teachers, rounds=30, topic="", max_chars=1_500_000,
                      save_every=5, rng=None, log=print):
    """Run `rounds` conversation rounds. Returns chars learned.

    Round = NeuroCrystal asks -> teacher answers -> brain learns Q&A ->
    brain drafts its own reply -> teacher corrects -> brain learns the
    correction. Teachers (if 2) alternate; the chat history follows the
    teacher, so each teacher remembers ITS conversation with the brain.
    """
    rng = rng or random.Random()
    questions = list(STARTER_QUESTIONS)
    # Its own curiosity words become questions -- it asks about what it
    # has half-learned, exactly like a student asking a teacher.
    for w in getattr(brain, "curiosity_queue", [])[:20]:
        questions.append(f"What is {w}, in simple words?")
    if topic:
        questions = [rng.choice(TOPIC_QUESTIONS).format(t=topic) for _ in questions[:8]] + questions
    rng.shuffle(questions)
    histories = {id(t): [{"role": "system", "content": SYSTEM}] for t in teachers}
    learned = 0
    failures = 0
    t0 = time.time()
    for i in range(rounds):
        if learned >= max_chars:
            log(f"  [cap] reached --max-chars={max_chars:,}, stopping early.")
            break
        teacher = teachers[i % len(teachers)]
        q = questions[i % len(questions)]
        hist = histories[id(teacher)]
        hist.append({"role": "user", "content": q})
        try:
            answer = _ask_teacher(teacher, hist)
        except Exception as e:
            # A dead server will fail every round the same way.
            msg = str(e)
            if "404" in msg or "not found" in msg.lower():
                log(f"  [{i+1}/{rounds}] teacher model problem: {e}")
                break
            failures += 1
            log(f"  [{i+1}/{rounds}] teacher hiccup ({failures}): {str(e)[:120]}")
            hist.pop()
            if failures >= 5:
                log("  Several failures in a row -- stopping. Check the teacher "
                    "is running (Ollama app on, or 4a llama-server window open).")
                break
            continue
        failures = 0
        if len(answer) < 25:
            hist.pop()
            continue
        hist.append({"role": "assistant", "content": answer})
        # 1) Learn the teacher's answer, framed as Q&A so the pattern
        #    "question -> sensible answer" crystallises in the cells.
        brain.learn_text(_sentence_clean(f"Question: {q} Answer: {answer}"))
        learned += len(answer)
        log(f"\n[{i+1}/{rounds}] via {teacher.name}")
        log(f"  NeuroCrystal asked: {q}")
        log(f"  Teacher answered:   {answer}")
        # 2) NeuroCrystal drafts its own reply; teacher corrects it.
        try:
            draft = brain.generate(q, use_intents=False, max_chars=200) or ""
        except Exception:
            draft = ""
        draft = _sentence_clean(draft, 300)
        if draft and len(draft) >= 15 and draft.lower() != answer.lower():
            check = hist + [{
                "role": "user",
                "content": (f"A tiny learning AI tried to answer \"{q}\" with: "
                            f"\"{draft}\" Is that correct and sensible? If yes, "
                            f"reply with exactly: CORRECT. If no, reply with "
                            f"only a corrected answer in simple English.")}]
            try:
                verdict = _ask_teacher(teacher, check)
            except Exception:
                verdict = ""
            if verdict and verdict.lower().strip(" .!") != "correct" and len(verdict) >= 25:
                brain.learn_text(_sentence_clean(f"Question: {q} Answer: {verdict}"))
                learned += len(verdict)
                log(f"  Draft was wrong -- learned correction: {verdict[:160]}")
                hist.append({"role": "assistant", "content": verdict})
            elif verdict:
                log("  Draft checked: CORRECT")
                hist.append({"role": "assistant", "content": answer})
        if (i + 1) % save_every == 0 or i == 0:
            b, g, tok = brain.stats()
            log(f"  ...tokens={tok:,} cells={len(brain.cells):,} "
                f"params={(b+g)/1e6:,.0f}M ({time.time()-t0:.0f}s)")
            try:
                brain.save()
            except Exception as e:
                log(f"  (checkpoint save skipped: {e})")
        # Keep histories short so a long run stays fast.
        if len(hist) > 21:
            del hist[1:7]
    return learned


def main(argv=None):
    ap = argparse.ArgumentParser(description="NeuroCrystal chats with local AIs and learns from them.")
    ap.add_argument("--teacher", choices=["ollama", "llamacpp", "both"], default="both",
                    help="default both: Qwen (Ollama) and your 12B (llama-server) alternate")
    ap.add_argument("--model", default="", help="Ollama model name (default: neurocrystal-qwen if installed, else your biggest working one)")
    ap.add_argument("--rounds", type=int, default=30, help="conversation rounds (default 30)")
    ap.add_argument("--topic", default="", help="optional: make every question about this topic")
    ap.add_argument("--max-chars", type=int, default=1_500_000)
    args = ap.parse_args(argv)
    if NeuroCrystalBrain is None:
        print("ERROR: brain could not be imported. Run 1_INSTALL_first.bat first.")
        return 1
    print("AI-to-AI learning: NeuroCrystal asks, local AIs answer and correct it.")
    print("IMPORTANT: quit the tray app first (F12) -- both save the same brain file.")
    print("Ctrl+C is safe: it saves what was learned so far.\n")
    teachers = build_teachers(args.teacher, args.model)
    if not teachers:
        print("\nNo teacher AI answered.")
        print("  Ollama path: open the Ollama app (or run: ollama list). Your Qwen should be listed.")
        print("  12B path:    run 4a_START_llama_server.bat and leave that window open.")
        return 1
    brain = NeuroCrystalBrain()
    try:
        run_conversations(brain, teachers, rounds=args.rounds, topic=args.topic,
                          max_chars=args.max_chars)
    except KeyboardInterrupt:
        print("\nInterrupted -- saving what was learned so far...")
    finally:
        try:
            brain.save()
            b, g, tok = brain.stats()
            print(f"\nDone. Total Params: {b+g:,} ({(b+g)/1e6:,.0f}M) | Tokens Read: {tok:,}")
            print("Test it: run 3_RUN_NeuroCrystal.bat and ask it the same questions.")
        except Exception as e:
            print(f"Save failed: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
