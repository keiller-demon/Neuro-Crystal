import os, hashlib, re, shutil
import numpy as np

try:
    from grammar import apply_grammar_mask, clean_text, polish
except ImportError:
    from .grammar import apply_grammar_mask, clean_text, polish  # type: ignore

# BUG FIX: was r"C:\NeuroCrystal\neuro_crystal_brain.npz" so the brain
# silently ignored the .npz shipped next to the code on any other path,
# and save() failed everywhere else. Now: next to brain.py, overridable
# with the NEUROCRYSTAL_BRAIN env var, falling back to the legacy path.
_HERE = os.path.dirname(os.path.abspath(__file__))
BRAIN_FILE = os.environ.get("NEUROCRYSTAL_BRAIN") or os.path.join(_HERE, "neuro_crystal_brain.npz")
_LEGACY_BRAIN_FILE = r"C:\NeuroCrystal\neuro_crystal_brain.npz"


class NeuroCrystalBrain:
    def __init__(self, d_model=384, n_layers=4, max_cells=10000000):
        self.d_model, self.n_layers, self.max_cells = d_model, n_layers, max_cells
        rng = np.random.default_rng(42)
        self.embed = rng.normal(0, 0.02, (256, d_model)).astype(np.float32)
        self.w_in = rng.choice([-1, 0, 1], (n_layers, d_model, d_model * 2)).astype(np.int8)
        self.w_out = rng.choice([-1, 0, 1], (n_layers, d_model * 2, d_model)).astype(np.int8)
        self.wavelet_5d = rng.normal(0, 0.01, (16, d_model)).astype(np.float32)
        self.head = np.zeros((d_model, 256), dtype=np.float32)
        self.cells = {}
        self.curiosity_queue = []
        self.tokens_learned = 0
        self.load()

    def stats(self):
        base = self.embed.size + self.w_in.size + self.w_out.size + self.wavelet_5d.size + self.head.size
        return base, len(self.cells) * 256, self.tokens_learned

    def forward_step(self, ctx, recent_out):
        if not ctx:
            return np.ones(256, dtype=np.float32) / 256
        x = self.embed[ctx[-1]] + self.wavelet_5d[sum(ctx) % 16]
        for l in range(self.n_layers):
            x = x + (np.maximum(0, x @ self.w_in[l]) @ self.w_out[l]) * 0.05
        raw_head = x @ self.head
        logits = raw_head / (np.linalg.norm(raw_head) + 1e-5)

        # Multi-scale concept-cell recall (prioritizes full phrases & grammar)
        for w in (2, 4, 8, 14, 20, 28):
            if len(ctx) >= w:
                k = hashlib.blake2b(bytes(ctx[-w:]), digest_size=8).digest()
                if k in self.cells:
                    c = self.cells[k].astype(np.float32)
                    logits += (c / (c.sum() + 1e-5)) * (w * 8.0)

        # GRAMMAR: hard constraint instead of two banned bytes.
        # Old code banned '\n'/'\r' and ANY repeated byte, which broke
        # legitimate words ("hello", "will", "book", "aa" in "aardvark").
        # apply_grammar_mask bans non-printables, enforces capital after
        # a terminator, no space before punctuation, no double spaces,
        # no mid-sentence capitals, and no triple-letter stutters.
        logits = apply_grammar_mask(logits, list(ctx), bytearray(recent_out))

        # Top-4 filter (kept, but sized safely for any vocab)
        k = min(4, logits.size)
        top_idx = np.argpartition(logits, -k)[-k:]
        mask = np.full_like(logits, -1e9)
        mask[top_idx] = logits[top_idx]
        mask -= np.max(mask)
        p = np.exp(mask)
        total = np.sum(p)
        if not np.isfinite(total) or total <= 0:  # never return NaN probs
            p = np.zeros(256, dtype=np.float32); p[32] = 1.0; return p
        return p / total

    def learn_text(self, text):
        # TRAIN ON CLEAN GRAMMAR: normalise first, so the cells/head only
        # ever see correctly capitalised, punctuated sentences.
        cleaned = clean_text(text)
        if len(cleaned) < 8:
            return
        data = cleaned.encode("utf-8", errors="ignore")
        if len(data) < 8:
            return

        for word in cleaned.split():
            alpha = "".join(ch for ch in word if ch.isalpha())
            if len(alpha) >= 5 and len(self.curiosity_queue) < 80 and alpha.lower() not in self.curiosity_queue:
                self.curiosity_queue.append(alpha.lower())

        for i in range(1, len(data)):
            t, ctx = data[i], data[max(0, i - 28):i]
            for w in (2, 4, 8, 14, 20, 28):
                if len(ctx) >= w:
                    if len(self.cells) >= self.max_cells and \
                            hashlib.blake2b(ctx[-w:], digest_size=8).digest() not in self.cells:
                        # At the cap: only reinforce EXISTING memories, do
                        # not silently drop new learning (and never prune).
                        continue
                    k = hashlib.blake2b(ctx[-w:], digest_size=8).digest()
                    if k not in self.cells:
                        self.cells[k] = np.zeros(256, dtype=np.uint16)
                    if self.cells[k][t] < 65000:
                        self.cells[k][t] += 1
            if i % 4 == 0:
                x = self.embed[ctx[-1]] + self.wavelet_5d[sum(ctx) % 16]
                self.head[:, t] += 0.002 * x
                self.head *= 0.999
        self.tokens_learned += len(data)

    def generate(self, prompt, max_chars=240, temp=0.35, use_intents=True, state=None):
        # Common questions ("How are you?", "What am I doing?") get a
        # direct sensible reply first; anything else is generated by the
        # trained brain (see responder.py for why this layer exists).
        # `state` carries live screen awareness (window/app/screen text)
        # so "what am I doing right now?" can use what eyes.py is seeing.
        if use_intents:
            try:
                from responder import intent_reply
                hit = intent_reply(prompt or "", state=state)
                if hit:
                    return polish(hit)
            except Exception:
                pass
        # Seed with a capitalised, punctuated prompt so grammar state is sane.
        seed = clean_text((prompt or "").strip())
        if not seed:
            seed = "Hello there."
        # If the prompt looks like a question, keep the '?' so the reply
        # itself starts a fresh capitalised sentence.
        ctx = list(seed.encode("utf-8", errors="ignore")) + [32]
        out = bytearray()
        temp = max(float(temp), 0.1)
        for _ in range(max_chars):
            p = self.forward_step(ctx, out)
            # temperature sharpening, guarded against overflow/NaN
            p = np.clip(p, 0, None)
            if p.sum() <= 0 or not np.isfinite(p).all():
                break
            p = np.power(p, 1.0 / temp)
            s = np.sum(p)
            if s <= 0 or not np.isfinite(s):
                break
            nxt = int(np.random.choice(256, p=p / s))
            out.append(nxt); ctx.append(nxt)
            if nxt in (46, 33, 63) and len(out) > 45:
                break
        raw = out.decode("utf-8", errors="ignore").strip()
        drafted = polish(raw)
        # Draft-editor pass (your Qwen 1.5B): the byte brain drafts, then
        # the small model checks/cleans the draft against the question.
        # Optional + fail-safe: off/unreachable -> draft as-is (see
        # drafter.py). Enable with NEUROCRYSTAL_DRAFTER=auto|ollama|llamacpp.
        try:
            from drafter import polish_draft
            edited, _used = polish_draft(prompt, drafted, state=state)
            return polish(edited)
        except Exception:
            return drafted

    def save(self, path=None):
        path = path or BRAIN_FILE
        # BUG (fixed): the old code PRUNED every cell seen only once
        # once the brain passed 90% of 1,000,000 cells (~200M params):
        #   if len(cells) > 900_000: cells = {k: v for ... if v.sum() > 1}
        # Most cells ARE seen once, so every autosave past the cap
        # threw away most of its memory -> 840k cells / 217M params
        # collapsed to ~300k cells / ~80M params on the next save,
        # i.e. "losing parameters" while learning. No pruning now.
        # The cap is 10,000,000 cells, and a .bak backup is kept so a
        # bad save can never shrink the brain unnoticed.
        if os.path.exists(path):
            try:
                shutil.copy2(path, path + ".bak")
            except Exception:
                pass
        keys = np.array(list(self.cells.keys()), dtype="S8") if self.cells else np.empty((0,), dtype="S8")
        vals = np.array(list(self.cells.values()), dtype=np.uint16) if self.cells else np.empty((0, 256), dtype=np.uint16)
        folder = os.path.dirname(os.path.abspath(path))
        if folder:
            os.makedirs(folder, exist_ok=True)
        # Atomic-ish write: a crash mid-save must not corrupt the brain.
        # NOTE: must end in .npz -- np.savez_compressed APPENDS .npz to
        # any filename that lacks it (path+".tmp" silently became
        # path+".tmp.npz", so os.replace() then found no such file).
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, embed=self.embed, w_in=self.w_in, w_out=self.w_out,
                            wavelet_5d=self.wavelet_5d, head=self.head, keys=keys, vals=vals,
                            tokens=np.array([self.tokens_learned]))
        os.replace(tmp, path)
        # Belt and braces: if numpy ever writes a doubled suffix, recover it.
        _alt = tmp + ".npz"
        if not os.path.exists(path) and os.path.exists(_alt):
            os.replace(_alt, path)

    def load(self, path=None):
        # Normal order, then backups, then the legacy C:\ path. If the
        # main file somehow has FEWER cells than its backup (e.g. an old
        # pruned save), the bigger backup wins -- memory is never lost.
        candidates = ([path] if path else
                      [BRAIN_FILE, BRAIN_FILE + ".bak", _LEGACY_BRAIN_FILE])
        best = None  # (cell_count, loaded_dict) -- biggest memory wins
        for cand in candidates:
            if not cand or not os.path.exists(cand):
                continue
            try:
                d = np.load(cand, allow_pickle=False)
                embed = d["embed"]
                # BUG FIX: a truncated/corrupt file used to crash startup.
                if embed.shape[0] != 256:
                    continue
                n = len(d["keys"]) if "keys" in d else 0
                if best is None or n > best[0]:
                    best = (n, {
                        "embed": embed, "w_in": d["w_in"], "w_out": d["w_out"],
                        "wavelet_5d": d["wavelet_5d"], "head": d["head"],
                        "tokens": int(d["tokens"][0]) if "tokens" in d else 0,
                        "keys": d["keys"], "vals": d["vals"],
                    })
            except Exception:
                continue
        if best is not None:
            d = best[1]
            self.embed, self.w_in, self.w_out = d["embed"], d["w_in"], d["w_out"]
            self.wavelet_5d, self.head = d["wavelet_5d"], d["head"]
            self.tokens_learned = d["tokens"]
            self.d_model = self.embed.shape[1]
            for k, v in zip(d["keys"], d["vals"]):
                self.cells[bytes(k)] = v
