"""Grammar layer for NeuroCrystal.

Two jobs:
  1. clean_text()  - normalise raw text (OCR / web / user typing) into clean,
     correctly-punctuated training sentences BEFORE the brain learns it.
     Garbage in -> garbage out, so training data is normalised first.
  2. apply_grammar_mask() - constrain *decoding* byte-by-byte so the model
     can only pick bytes that keep the sentence grammatical so far:
       - never emit control / non-printable bytes, newlines or tabs
       - first letter capitalised, capital after . ! ? (i.e. "Hello. World")
       - no space before . , ! ? ; : or apostrophes; no double spaces
       - no capital letters mid-sentence (except the pronoun "I")
       - no triple-letter stutters ("aaa"), but double letters are fine
         ("hello", "will", "book" -- the old code banned those!)
       - a sentence must end with . ! or ? and not end on a space
  3. polish() - final tidy-up of a generated reply (in case a learned
     pattern still slipped something odd past the mask).

This is a *hard* grammar constraint, not a hope that the model learned
punctuation. Combined with trained-on-clean-text cells, output stays
readable English even when the underlying byte model is weak.
"""
import re

# Bytes that are allowed to be *considered*. Deliberately a small,
# sentence-only alphabet: letters, digits, space, and . , ! ? ' -
# Brackets, slashes, colons, URLs and symbols like ( ) / : = @ are
# banned outright -- old training data leaked them into replies
# ("...from the mradermachor(uned... subdomain/path ...").
PRINTABLE = frozenset(
    list(range(65, 91))          # A-Z
    + list(range(97, 123))       # a-z
    + list(range(48, 58))        # 0-9
    + [32, 46, 44, 33, 63, 39, 45]  # space . , ! ? ' -
)
SPACE = 32
PERIOD, BANG, QUESTION = 46, 33, 63
COMMA, SEMI, COLON = 44, 59, 58
APOSTROPHE = 39
TERMINATORS = (PERIOD, BANG, QUESTION)


def _is_upper(b):
    return 65 <= b <= 90


def _is_lower(b):
    return 97 <= b <= 122


def _is_letter(b):
    return 65 <= b <= 90 or 97 <= b <= 122


def apply_grammar_mask(logits, prompt, out):
    """Ban bytes that would break grammar. Mutates and returns logits.

    `prompt` is the context so far (list of ints, includes the prompt text)
    and `out` is what has been generated so far (bytearray).
    """
    seq = list(prompt) + list(out)
    for b in range(256):
        if b not in PRINTABLE:
            logits[b] = -1e9

    # --- Sentence-start state -------------------------------------------
    # At the very start, or right after a terminator (+optional space),
    # the next letter must be a capital.
    stripped = [b for b in seq if b != SPACE]
    at_start = not stripped
    after_terminator = bool(stripped) and stripped[-1] in TERMINATORS
    # "well. " -> next letter capital; also handle quote/bracket after period.
    if after_terminator:
        at_start = True

    for b in range(256):
        if at_start and _is_lower(b):
            logits[b] = -1e9
        if not at_start and _is_upper(b):
            # Allow capital "I" only as a standalone word: " I " / " I'" / " I,"
            if b == ord("I"):
                prev = seq[-1] if seq else SPACE
                nxt_ok = prev == SPACE  # will be checked again next step
                if prev != SPACE:
                    logits[b] = -1e9
            else:
                logits[b] = -1e9

    # --- Space rules ------------------------------------------------------
    last = seq[-1] if seq else SPACE
    if last == SPACE:
        logits[SPACE] = -1e9                      # no double spaces
        if at_start:
            # sentence start: only a capital letter (or quote) may follow
            for b in range(256):
                if _is_letter(b) and not _is_upper(b):
                    logits[b] = -1e9
    # No space before punctuation.
    if seq and last != SPACE:
        pass  # space itself is fine here
    for b in (PERIOD, BANG, QUESTION, COMMA, SEMI, COLON, APOSTROPHE):
        if last == SPACE and not at_start:
            logits[b] = -1e9
    # Punctuation may not start a sentence / follow another punctuation
    # (except apostrophe inside a word, e.g. "don't", and ".5" style numbers).
    if at_start:
        for b in (PERIOD, BANG, QUESTION, COMMA, SEMI, COLON):
            logits[b] = -1e9
    if last in (PERIOD, BANG, QUESTION, COMMA, SEMI, COLON):
        for b in (PERIOD, BANG, QUESTION, COMMA, SEMI, COLON):
            logits[b] = -1e9
    # Apostrophe only after a letter and before a letter (contractions).
    if not _is_letter(last):
        logits[APOSTROPHE] = -1e9

    # --- No triple stutter ("aaa"), doubles are fine ----------------------
    if len(seq) >= 2 and seq[-1] == seq[-2] and last != SPACE:
        logits[last] = -1e9

    # --- Must be able to end: don't let it drift forever on spaces --------
    # (Handled by caller length limit + polish(); here just prevent a
    # trailing space being the "final" char by keeping letters available.)

    # Safety: never ban everything.
    try:
        alive = int((logits > -1e8).sum())
    except Exception:
        alive = sum(1 for v in logits if v > -1e8)
    if alive == 0:
        for b in PRINTABLE:
            if _is_lower(b):
                logits[b] = 0.0
    return logits


# ---------------------------------------------------------------------------
def clean_text(text):
    """Normalise raw text into clean training sentences.

    - drops non-printable / control characters, URLs, and markdown noise
    - collapses whitespace
    - fixes spacing around punctuation ("hello .world" -> "Hello. World")
    - capitalises sentence starts and the pronoun "I"
    - drops fragments shorter than 3 words (OCR junk)
    - ensures every kept sentence ends with . ! or ?
    """
    if not text:
        return ""
    text = text.replace("\r", "\n")
    # Drop URLs (they teach the brain link soup, not English).
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Keep only printable ASCII + basic punctuation/apostrophes.
    text = "".join(ch if (32 <= ord(ch) < 127 or ch == "\n") else " " for ch in text)
    # Fix spacing: no space before punctuation, one space after . , ! ? ;
    text = re.sub(r"\s+([,.;:!?'])", r"\1", text)
    text = re.sub(r"([.!?])(\S)", r"\1 \2", text)
    text = re.sub(r"([,;:])([A-Za-z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text)

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = []
    for s in sentences:
        s = s.strip(" \t\n-*>#|")
        words = [w for w in s.split() if any(c.isalpha() for c in w)]
        if len(words) < 3:
            continue
        # Capitalise first letter.
        for i, ch in enumerate(s):
            if ch.isalpha():
                s = s[:i] + ch.upper() + s[i + 1:]
                break
        # Lowercase stray mid-sentence capitals (keep "I").
        chars = list(s)
        for i, ch in enumerate(chars):
            if ch.isupper() and i > 0:
                prev_word_start = chars[i - 1] == " "
                if prev_word_start and ch != "I":
                    # Could be a proper noun; only lower it if the whole
                    # word is not shouted and previous char was not '.'.
                    word = re.match(r"[A-Za-z']+", "".join(chars[i:i + 20])).group(0)
                    if word.lower() not in _PROPER_KEEP:
                        chars[i] = ch.lower()
        s = "".join(chars)
        # Fix standalone lowercase "i" -> "I".
        s = re.sub(r"\bi\b(?=['\s,.;:!?]|$)", "I", s)
        # Remove space before apostrophes already done; ensure ending.
        s = s.rstrip()
        if s and s[-1] not in ".!?":
            s += "."
        # Collapse any remaining double spaces.
        s = re.sub(r" {2,}", " ", s).strip()
        if len(s.split()) >= 3:
            kept.append(s)
    return " ".join(kept)


_PROPER_KEEP = {"i", "english", "american", "british"}


def polish(text):
    """Final tidy-up for a generated reply.

    Deliberately NOT clean_text(): a reply may legitimately be short
    ("Hello there."), and generate() already enforced grammar move by
    move, so here we only capitalise, fix spacing, and add a terminator.
    """
    if not text or not text.strip():
        return "I am still learning how to answer that."
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", text)
    text = re.sub(r"\bi\b(?=['\s,.;:!?]|$)", "I", text)
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    if text and text[-1] not in ".!?":
        text += "."
    text = _unglue(text)  # handles 3-word glues like "stillcomesfrom" in one pass
    words = text.split()
    if len(words) < 2:
        return "I am still learning how to answer that."
    return text


# The byte model sometimes drops the space between words
# ("stillcomesfrom the trained brain"). Split a glued word only when
# it cleanly breaks into two common words -- otherwise leave it alone,
# so real words ("something", "understand") are never mangled.
_COMMON = {
    "still", "comes", "from", "the", "a", "an", "and", "or", "to", "of",
    "in", "on", "at", "is", "are", "was", "were", "am", "it", "this",
    "that", "you", "your", "I", "we", "they", "he", "she", "with",
    "for", "by", "about", "more", "unusual", "proper", "answers",
    "answer", "brain", "trained", "learning", "learn", "can", "will",
    "would", "should", "do", "does", "did", "not", "no", "yes", "get",
    "gets", "give", "gives", "make", "makes", "take", "takes", "see",
    "sees", "hear", "hears", "know", "knows", "think", "believe",
    "want", "wants", "need", "needs", "like", "likes", "love", "really",
    "very", "just", "also", "now", "then", "today", "here", "there",
    "when", "if", "but", "so", "because", "while", "what", "who",
    "where", "when", "why", "how", "my", "me", "us", "them", "him",
    "her", "his", "hers", "our", "their", "its", "it's", "don't",
    "can't", "won't", "i'm", "you're", "we're", "they're", "that's",
    "what's", "there's", "here's", "something", "anything", "nothing",
    "everything", "someone", "everyone", "other", "another", "each",
    "every", "all", "any", "some", "much", "many", "more", "most",
    "less", "least", "good", "better", "best", "well", "great",
    "right", "wrong", "true", "false",
}


def _best_split(word):
    """Split `word` (lowercase, no punctuation) into 2+ common words, or None.
    Dynamic programming: fewest pieces wins, then longest first piece.
    This handles 3-word glues like 'stillcomesfrom' -> still / comes / from,
    which a two-way split cannot (hence the old bug)."""
    n = len(word)
    # dp[i] = best (pieces_tuple) for word[i:], None if impossible
    dp = [None] * (n + 1)
    dp[n] = ()
    for i in range(n - 1, -1, -1):
        best = None
        for j in range(i + 2, min(n, i + 12) + 1):
            piece = word[i:j]
            if piece in _COMMON and dp[j] is not None:
                cand = (piece,) + dp[j]
                if best is None or (len(cand), -len(cand[0])) < (len(best), -len(best[0])):
                    best = cand
        dp[i] = best
    if dp[0] and len(dp[0]) >= 2:
        return dp[0]
    return None


def _unglue(text):
    out = []
    for tok in re.findall(r"\S+|\s+", text):
        if tok.isspace() or len(tok) < 8:
            out.append(tok)
            continue
        m = re.match(r"^(\W*)(.*?)(\W*)$", tok)
        if not m:
            out.append(tok)
            continue
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        low = core.lower()
        if low in _COMMON or not core.isalpha():
            out.append(tok)
            continue
        pieces = _best_split(low)
        if pieces:
            joined = " ".join(pieces)
            if core[:1].isupper():
                joined = joined[:1].upper() + joined[1:]
            out.append(f"{lead}{joined}{trail}")
        else:
            out.append(tok)
    return "".join(out)
