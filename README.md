# NeuroCrystal

An experimental byte-pattern learning assistant for Windows.

NeuroCrystal is **not** a neural transformer like GPT or Llama. Its brain
(`brain.py`) is a small embed/head matrix plus millions of hash-keyed
n-gram "cells" that remember which byte usually follows a given byte
sequence. Its "parameter" counter mostly reflects those stored cells,
so the number is **not comparable** to an LLM's parameter count — a
200M-cell NeuroCrystal does not reason like a 200M-parameter transformer.

What it *can* do:

- Speak grammatical English (hard grammar layer in `grammar.py`)
- Learn from text you feed it, from screen OCR, and from PC audio
  (loopback microphone + offline Vosk speech recognition)
- Answer awareness questions ("What are you seeing/hearing/doing?")
- Learn by talking to local LLMs (Ollama / llama.cpp) — as a teacher,
  a draft checker, or a conversation partner it learns corrections from
- Press safe keys / type / click in simple visible games, behind an
  explicit opt-in toggle with an F12 killswitch

Be honest about the limits: it pattern-matches. It does not reason,
plan, or understand. Anything it was never fed, it will answer with
fluent nonsense. A bigger local LLM acting as teacher/editor is what
makes replies sensible.

## Quick start (Windows, beginner-friendly)

Double-click the `.bat` files in order. They auto-find Python
3.13 → 3.12 → 3.11 → 3.14 → 3.10 (`py` launcher).

0. `0_TRAIN_starter_brain.bat` — build the starter brain from
   `starter_knowledge.txt` (basic English, ~10-year-old level)
1. `1_INSTALL_first.bat` — installs dependencies
2. `2_TRAIN_grammar.bat` — grammar training rounds
3. `3_RUN_NeuroCrystal.bat` — run it (tray icon near the clock)

Optional teacher/checker modes:

- `4_DISTILL_from_teacher.bat` — learn from an Ollama model
- `4a_START_llama_server.bat` + `4b_DISTILL_from_llama.bat` — learn
  from a raw GGUF via llama.cpp server mode
- `5_RUN_with_Qwen_checker.bat` — a small model checks/cleans drafts
- `6_LEARN_by_talking_to_AIs.bat` — conversation learning with local AIs

## Training your own brain

- `starter_knowledge.txt` is a small, clean English corpus at roughly
  10-year-old level. Run `0_TRAIN_starter_brain.bat` to build
  `neuro_crystal_brain.npz` from it. To retrain from scratch:

  ```
  py distill.py --teacher corpus --file starter_knowledge.txt --fresh
  ```

- Then improve it with `distill.py` (teachers above), the AI-to-AI
  conversation learners, or just chatting with it — it learns from
  your messages too.

## Safety notes

- Screen/audio learning is **opt-in** (tray toggles). Hearing uses a
  silence gate and confidence threshold so muted/silent audio is not
  hallucinated into lessons.
- Device/game control is **OFF by default**. F12 stops everything.
  There is no aimbot, no anti-cheat bypass, no process injection.
  Many online games ban automation — single-player/offline only.
- The starter brain is built only from the bundled
  `starter_knowledge.txt`. Do not publish a brain trained on your
  personal screen/audio/chat history.

## License

**MITNC-1.0 (MIT + NO CLAUDE)** — see `LICENSE`.

MIT terms, plus one extra condition: this software (code, docs, data,
or outputs) may not be used by Anthropic, or to train/improve Claude
or any Anthropic model. All other MIT rights above still apply.
