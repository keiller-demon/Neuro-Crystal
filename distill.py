"""Distill a TEACHER model into NeuroCrystal's byte cells.

THE HONEST PICTURE
------------------
Classic distillation = train a small student to match a big teacher's
*output probabilities* (soft labels) on lots of text. That needs a
matching architecture + differentiable training (PyTorch).

NeuroCrystal is NOT a neural net you can backprop through:
  embed/head (tiny matrix) + hash-keyed n-gram counters ("cells").
Its "knowledge" is: given the last 2..28 bytes, which byte usually
followed. So we distill in the only form it can absorb:

  TEACHER generates / provides good English text
    -> we run that text through NeuroCrystal.learn_text()
    -> the teacher's word-order *patterns* crystallise into cells.

That is real distillation of *behaviour patterns*, not of weights:
the student cannot learn facts/reasoning the byte model has no
capacity for, no matter how good the teacher is. Expect: much more
fluent, sensible sentences; NOT a mini-GPT brain.

TEACHER OPTIONS (pick one, offline after download)
---------------------------------------------------
0) llama.cpp GGUF via llama-server  (for raw .gguf files run in a terminal --
   Ollama CANNOT load these, hence the HTTP 404s. Start the server first:)
       llama-server -m C:\\path\\to\\model.gguf --port 8080 -c 4096
       python distill.py --teacher llamacpp --samples 200
   (different port? set env LLAMA_SERVER_URL=http://localhost:PORT)
A) Local LLM via Ollama  (best, free, runs on your PC)
     1. Install Ollama from ollama.com
     2. ollama pull llama3.2:3b        (or qwen2.5:3b, ~2 GB)
     3. python distill.py --teacher ollama --topic "everyday life"
B) Hugging Face text-generation model (needs internet once, PyTorch ~2GB)
     python distill.py --teacher hf --model gpt2 --topic "everyday life"
C) Corpus file (no teacher model at all -- plain text you already have)
     python distill.py --teacher corpus --file book.txt
   (You can also feed several files: --file a.txt --file b.txt)

Every mode ends the same way: brain.save() (with the .bak backup),
then prints sample replies so you can SEE if distillation helped.

SAFETY: generated text is cleaned by grammar.clean_text() inside
learn_text(), and capped (--max-chars) so a runaway teacher cannot
fill your disk/RAM with cells. Ctrl+C is safe: it saves first.
"""
import argparse
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    from brain import NeuroCrystalBrain  # noqa: E402
except Exception:  # e.g. numpy missing -- CLI will report it clearly in main()
    NeuroCrystalBrain = None  # type: ignore
from grammar import clean_text       # noqa: E402

PROMPT_SEEDS = [
    "The history of the Roman empire began when",
    "To make a good omelette, first you should",
    "Photosynthesis is important because plants",
    "When learning a new language, it helps to",
    "The city woke up early and people",
    "In a small village by the sea, an old fisherman",
    "Electric cars are becoming popular because",
    "Good exercise should be done every day so that",
    "The detective looked at the footprints and",
    "Before you plant tomatoes in spring, you need to",
    "Money helps people because it allows them to",
    "The moon rises at night and shines",
    "If it rains tomorrow, we will probably",
    "My grandmother used to tell stories about",
    "A healthy breakfast usually includes",
    "Computers became smaller over time because",
    "The children walked to school and on the way",
    "Winter in the mountains is cold, so people",
    "To write a good essay, you should first",
    "Birds migrate south in autumn because they",
]


# ---------------------------------------------------------------------------
def ollama_list_models():
    """Names of models already installed in Ollama (no download)."""
    import urllib.request, json
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=15) as r:
        data = json.loads(r.read().decode())
    return [m.get("name", "") for m in data.get("models", []) if m.get("name")]


def ensure_ollama_running(timeout_s=30):
    """If Ollama's server is not answering, try to start it.

    Your 12B model file existing != Ollama running. `ollama serve`
    starts the server (or the Ollama app icon in the tray does).
    We start it detached so distillation can retry for a bit.
    Returns True if Ollama answers within the timeout.
    """
    import subprocess, time as _t
    def _answers():
        try:
            ollama_list_models()
            return True
        except Exception:
            return False
    if _answers():
        return True
    print("Ollama is not running yet -- starting it for you (ollama serve)...")
    try:
        # CREATE_NO_WINDOW keeps a console box off your screen on Windows.
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, **kwargs)
    except FileNotFoundError:
        print("  -> 'ollama' command not found. Install Ollama from ollama.com, "
              "or if you use a different local server (LM Studio etc.), "
              "start it and pass --model with its API separately.")
        return False
    except Exception as e:
        print(f"  -> could not start Ollama: {type(e).__name__}: {e}")
        return False
    deadline = _t.time() + timeout_s
    while _t.time() < deadline:
        if _answers():
            print("  -> Ollama is running.")
            return True
        _t.sleep(1.5)
    print("  -> Ollama still not answering. Open the Ollama app once, or run "
          "`ollama serve` in PowerShell and keep that window open.")
    return False


def _probe_model(name):
    """True if Ollama can actually LOAD and answer with this model.

    `ollama list` / /api/tags can show names whose files Ollama cannot
    load (half-downloaded, wrong folder, a name created for another
    tool) -- those return HTTP 404 'try pulling it first' on generate.
    Listing is not proof; a tiny real generation is.
    """
    try:
        out = teacher_ollama("Say hello in one short sentence.", name, 16)
        return bool((out or "").strip())
    except Exception as e:
        print(f"  skip '{name}': Ollama cannot load it ({str(e)[:160]})")
        return False


def pick_teacher_model(requested=None):
    """Resolve which Ollama model to use.

    Priority: explicit --model > biggest installed model (size in name:
    a 12b Q2 beats a 3b every time) > llama3.2:3b default.
    Every candidate is probe-tested with a tiny generation first, so a
    listed-but-unloadable name (HTTP 404) is skipped automatically.
    Prints what is installed so the user can see their model was found.
    """
    try:
        installed = ollama_list_models()
    except Exception:
        # Server off != model missing. Try to start it, then retry once.
        if not ensure_ollama_running():
            raise RuntimeError(
                "Could not reach Ollama (connection refused -- its server is off). "
                "Your model file is fine; Ollama just is not running. "
                "Open the Ollama app, or run `ollama serve`, then re-run.")
        installed = ollama_list_models()
    if not installed:
        raise RuntimeError("Ollama has no models installed. Run: ollama pull llama3.2:3b")
    print("Installed Ollama models:")
    for name in installed:
        print(f"  - {name}")
    import re as _re
    def size_of(name):
        m = _re.search(r"(\d+(?:\.\d+)?)\s*b\b", name.lower())
        return float(m.group(1)) if m else 0.0

    if requested and requested.lower() not in ("auto", ""):
        # Accept exact, or a loose match so "12b" / partial names work.
        low = requested.lower()
        match = None
        for name in installed:
            if name.lower() == low:
                match = name
                break
        if match is None:
            for name in installed:
                if low in name.lower():
                    match = name
                    break
        if match is None:
            raise RuntimeError(
                f"Model '{requested}' not found in Ollama. Installed: {installed}. "
                "Re-run with --model auto to use a working model.")
        if _probe_model(match):
            print(f"Using requested model: {match}")
            return match
        raise RuntimeError(
            f"Ollama lists '{match}' but cannot load it (404 'try pulling it first'). "
            "That usually means an incomplete download or a model created for a "
            "different tool. Try --model auto (it probe-tests others), or pull it "
            f"properly: ollama pull {match}")
    # Auto: biggest first, but ONLY among models that actually load.
    ranked = sorted(installed, key=size_of, reverse=True)
    print("Probe-testing models (small test generation each)...")
    for name in ranked:
        if _probe_model(name):
            print(f"Auto-picked working model: {name} ({size_of(name):g}B)" if size_of(name)
                  else f"Auto-picked working model: {name}")
            print("Tip: a small model is FASTER per paragraph; a 12B is smarter. "
                  "For speed you can pass --model <small-name>.")
            return name
    raise RuntimeError(
        "Ollama lists these models "
        f"{installed} but cannot LOAD any of them (404). This happens with "
        "half-downloaded files copied by hand, or models made for another "
        "tool (e.g. LM Studio GGUFs are not Ollama models until imported). "
        "Fix in PowerShell:  ollama pull llama3.2:3b   then re-run this.")


def teacher_ollama(prompt, model, max_tokens):
    import urllib.request, json, urllib.error
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": max_tokens, "temperature": 0.85, "top_p": 0.95},
    }).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate", data=payload,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read().decode()).get("response", "")
    except urllib.error.HTTPError as e:
        # Common: model name mismatch, or model still downloading.
        body = e.read().decode(errors="ignore")[:300]
        raise RuntimeError(f"Ollama HTTP {e.code} for model '{model}': {body}") from e
    except Exception as e:
        # Server died mid-run (sleep, crash, RAM). Try to revive once.
        if ensure_ollama_running(timeout_s=20):
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read().decode()).get("response", "")
        raise RuntimeError(
            f"Ollama stopped responding ({type(e).__name__}). "
            "Check `ollama list` and that the model is fully downloaded.") from e


LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://localhost:8080")


def teacher_llamacpp(prompt, model, max_tokens):
    """Talk to `llama-server` (llama.cpp's HTTP server) -- for raw .gguf
    models the user runs in a terminal, which Ollama cannot load.

    Start it (separate PowerShell window):
        llama-server -m C:\\path\\to\\model.gguf --port 8080 -c 4096
    It exposes an OpenAI-compatible /v1/chat/completions endpoint.
    `model` is ignored (the loaded GGUF is whatever the server holds),
    or set LLAMA_SERVER_URL to http://host:port if not port 8080.
    """
    import urllib.request, json, urllib.error
    url = LLAMA_SERVER_URL.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.85,
        "top_p": 0.95,
        "stream": False,
    }).encode()
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.loads(r.read().decode())
        return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="ignore")[:300]
        raise RuntimeError(f"llama-server HTTP {e.code} at {url}: {body}") from e
    except Exception as e:
        raise RuntimeError(
            f"Could not reach llama-server at {url} ({type(e).__name__}). "
            "Start it in another PowerShell window, e.g.: "
            "llama-server -m C:\\path\\to\\your-model.gguf --port 8080 -c 4096 "
            "then re-run. (Or set LLAMA_SERVER_URL if you use another port.)") from e


def probe_llamacpp():
    """True if a llama-server answers a tiny generation."""
    try:
        out = teacher_llamacpp("Say hello in one short sentence.", "", 16)
        return bool((out or "").strip())
    except Exception as e:
        print(f"  llama-server probe failed: {e}")
        return False


def teacher_hf(prompt, model, max_tokens, cache):
    # Lazy imports: only needed for --teacher hf, and they are heavy.
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    key = model
    if key not in cache:
        tok = AutoTokenizer.from_pretrained(model)
        mdl = AutoModelForCausalLM.from_pretrained(model)
        mdl.eval()
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        cache[key] = (tok, mdl)
    tok, mdl = cache[key]
    ids = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = mdl.generate(
            **ids, max_new_tokens=max_tokens, do_sample=True,
            temperature=0.85, top_p=0.95,
            pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def distill_from_teacher(brain, teacher, model, topic="", samples=200,
                         max_tokens=220, max_chars=2_000_000, hf_cache=None):
    """Generate `samples` teacher continuations and crystallise them."""
    if teacher == "ollama":
        model = pick_teacher_model(model)
    elif teacher == "llamacpp":
        # The loaded .gguf is whatever llama-server holds -- probe it so
        # a missing server fails fast with instructions, not 200 errors.
        if not probe_llamacpp():
            raise RuntimeError(
                "llama-server is not answering. Start it in another PowerShell "
                "window (keep it open):  llama-server -m <your.gguf> --port 8080 -c 4096")
        print(f"Using llama.cpp server at {LLAMA_SERVER_URL} (your GGUF model).")
    seeds = list(PROMPT_SEEDS)
    random.shuffle(seeds)
    if topic:
        seeds = [f"Write a short paragraph about {topic}. {s}" for s in seeds] + seeds
    learned_chars = 0
    t0 = time.time()
    failures = 0
    for i in range(samples):
        if learned_chars >= max_chars:
            print(f"  [cap] reached --max-chars={max_chars:,}, stopping early.")
            break
        prompt = seeds[i % len(seeds)]
        try:
            if teacher == "ollama":
                text = teacher_ollama(prompt, model, max_tokens)
            elif teacher == "llamacpp":
                text = teacher_llamacpp(prompt, model, max_tokens)
            else:
                text = teacher_hf(prompt, model, max_tokens, hf_cache if hf_cache is not None else {})
        except Exception as e:
            # A 404 'model not found' will fail EVERY sample the same
            # way -- never burn 200 samples finding out. Stop at once.
            msg = str(e)
            if "404" in msg or "not found" in msg.lower() or "try pulling" in msg.lower():
                print(f"  [{i + 1}/{samples}] INSUFFICIENT MODEL: {e}")
                print("  Stopping now (every sample would fail the same way). "
                      "The probe-test in pick_teacher_model should have caught this -- "
                      "re-run, or pull a model: ollama pull llama3.2:3b")
                failures = 999  # force stop below
                break
            # One bad sample (server hiccup, empty reply...) must not
            # kill a 200-sample run. Count it, save progress, move on;
            # bail out only after several failures in a row.
            failures += 1
            print(f"  [{i + 1}/{samples}] sample failed: {e}")
            if failures >= 5:
                print("  Several failures in a row -- stopping. "
                      "Check Ollama is running (`ollama list`), then re-run.")
                break
            continue
        failures = 0
        cleaned = clean_text(prompt + " " + text)
        if len(cleaned) < 40:
            continue
        brain.learn_text(cleaned)
        learned_chars += len(cleaned)
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  [{i + 1}/{samples}] tokens={brain.tokens_learned:,} "
                  f"cells={len(brain.cells):,} "
                  f"params={sum(brain.stats()[:2])/1e6:,.0f}M "
                  f"({time.time() - t0:.0f}s)")
        # Checkpoint every 20 samples: a crash must never lose learning.
        if (i + 1) % 20 == 0:
            try:
                brain.save()
            except Exception as e:
                print(f"  (checkpoint save skipped: {e})")
    return learned_chars


def distill_from_corpus(brain, files):
    total = 0
    for path in files:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        brain.learn_text(text)
        total += len(text)
        print(f"  learned {path}: tokens={brain.tokens_learned:,}, cells={len(brain.cells):,}")
    return total


def report(brain):
    b, g, tok = brain.stats()
    print(f"\nDistillation done. Total Params: {b+g:,} ({(b+g)/1e6:,.0f}M) | Tokens Read: {tok:,}")
    print("Sample replies (brain only, no canned intents):")
    for prompt in ["Hello, how are you?", "Tell me about the moon.",
                   "What happens when it rains?", "How do I make tea?"]:
        print(f"\nQ: {prompt}\nA: {brain.generate(prompt, use_intents=False)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Distill a teacher into NeuroCrystal (byte-pattern student).")
    ap.add_argument("--teacher", choices=["ollama", "hf", "corpus", "llamacpp"], default="ollama",
                    help="ollama = Ollama server; llamacpp = llama-server with your .gguf (port 8080, "
                         "or LLAMA_SERVER_URL env); hf = HuggingFace; corpus = text file(s)")
    ap.add_argument("--model", default="auto",
                    help="Ollama model name (default: auto = your biggest installed model, e.g. your 12B), "
                         "or HF repo id for --teacher hf")
    ap.add_argument("--topic", default="", help="Optional topic focus for teacher prompts")
    ap.add_argument("--samples", type=int, default=200, help="Teacher generations (default 200)")
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--max-chars", type=int, default=2_000_000,
                    help="Stop after learning this many chars (default 2,000,000)")
    ap.add_argument("--file", action="append", default=[],
                    help="Corpus file(s) for --teacher corpus (repeatable)")
    ap.add_argument("--fresh", action="store_true",
                    help="Start from an empty brain instead of loading the saved one")
    args = ap.parse_args(argv)

    if NeuroCrystalBrain is None:
        print("ERROR: numpy/brain could not be imported. Run 1_INSTALL_first.bat first.")
        return 1
    brain = NeuroCrystalBrain()
    if args.fresh:
        brain.cells.clear(); brain.head[:] = 0; brain.tokens_learned = 0
        print("Fresh brain (existing cells discarded for this run).")

    try:
        if args.teacher == "corpus":
            if not args.file:
                ap.error("--teacher corpus needs at least one --file")
            print(f"Distilling corpus ({len(args.file)} file(s))...")
            distill_from_corpus(brain, args.file)
        else:
            print(f"Distilling teacher={args.teacher} model={args.model} "
                  f"samples={args.samples} topic={args.topic or '(mixed)'}...")
            print("This can take a while -- Ctrl+C saves what was learned so far.")
            if args.teacher == "ollama" and args.model.lower() in ("auto", ""):
                print("Using --model auto: your biggest installed Ollama model "
                      "(your 12B Q2 is perfect -- smarter text, a bit slower per paragraph).")
            distill_from_teacher(brain, args.teacher, args.model, topic=args.topic,
                                 samples=args.samples, max_tokens=args.max_tokens,
                                 max_chars=args.max_chars)
    except KeyboardInterrupt:
        print("\nInterrupted -- saving what was learned so far...")
    except RuntimeError as e:
        # Teacher unreachable etc.: short human message, NO traceback wall.
        print(f"\nDistillation stopped: {e}")
        print("Your brain so far is saved below -- nothing was lost.")
    finally:
        try:
            brain.save()
            report(brain)
        except Exception as e:
            print(f"Save/report failed: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
