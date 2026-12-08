"""Deterministic validation and application of LLM-proposed find/replace edits.

Only text inside an accepted edit's span can change, so preservation is guaranteed by construction.
"""

import difflib
import re

MAX_FIND_WORDS = 45        # larger spans are paragraph rewrites, which are forbidden
MAX_GROWTH_WORDS = 15      # an edit may not add much more text than it removes
MAX_DELETE_WORDS = 20      # deleting more than a clause is a rewrite
BUDGET_FRACTION = 0.30     # at most ~30% of an article's words may change (humans: 1-4%, worst case ~40%)
BUDGET_MIN_WORDS = 25
MAX_REPEAT = 3             # a repeated wrong string (heading + body) may be fixed in up to 3 places

_QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"', "′": "'", "´": "'"}
_DASHES = {"–": "-", "—": "-", "−": "-"}


# ---------------------------------------------------------------------------
# Locating spans
# ---------------------------------------------------------------------------

def _fuzzy_pattern(find: str) -> re.Pattern:
    """Regex tolerant to whitespace runs, quote styles and dash styles."""
    parts = []
    i = 0
    while i < len(find):
        ch = find[i]
        if ch.isspace():
            while i < len(find) and find[i].isspace():
                i += 1
            parts.append(r"\s+")
            continue
        if ch in "'\"" or ch in _QUOTES:
            parts.append(r"[\"'‘’“”′´]")
        elif ch == "-" or ch in _DASHES:
            parts.append(r"[-–—−]")
        else:
            parts.append(re.escape(ch))
        i += 1
    return re.compile("".join(parts))


def locate(text: str, find: str):
    """Return a list of (start, end) spans where `find` occurs (exact first, then fuzzy)."""
    if not find:
        return []
    spans, start = [], 0
    while True:
        k = text.find(find, start)
        if k < 0:
            break
        spans.append((k, k + len(find)))
        start = k + 1
    if spans:
        return spans
    stripped = find.strip()
    if not stripped:
        return []
    return [m.span() for m in _fuzzy_pattern(stripped).finditer(text)]


# ---------------------------------------------------------------------------
# Evidence check
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\d[\d,.]*\d|\d|[^\W_]+", re.UNICODE)


def tokens(s: str):
    out = []
    for t in _TOKEN_RE.findall(s.lower()):
        if t[0].isdigit():
            t = t.replace(",", "").rstrip(".")
        out.append(t)
    return out


def _evidence_in_source(evidence: str, source_tokens: list, source_trigrams: set) -> bool:
    ev = tokens(evidence)
    if not ev:
        return False
    if len(ev) < 3:
        sset = set(source_tokens)
        return all(t in sset for t in ev)
    grams = [tuple(ev[i:i + 3]) for i in range(len(ev) - 2)]
    hit = sum(g in source_trigrams for g in grams)
    return hit / len(grams) >= 0.6


def _new_tokens(find: str, replace: str):
    remaining = tokens(find)
    new = []
    for t in tokens(replace):
        if t in remaining:
            remaining.remove(t)
        else:
            new.append(t)
    return new


def changed_word_count(find: str, replace: str) -> int:
    """Words actually changed between find and replace (context words copied unchanged are free)."""
    a, b = find.split(), replace.split()
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")


class ChangeBudget:
    """Caps the total number of words an article's edits may touch."""

    def __init__(self, body: str):
        self.limit = max(BUDGET_MIN_WORDS, int(BUDGET_FRACTION * len(body.split())))
        self.used = 0

    def take(self, find: str, replace: str, times: int = 1) -> bool:
        cost = changed_word_count(find, replace) * times
        if self.used + cost > self.limit:
            return False
        self.used += cost
        return True


class SourceIndex:
    def __init__(self, source: str):
        self.tokens = tokens(source)
        self.token_set = set(self.tokens)
        self.trigrams = {tuple(self.tokens[i:i + 3]) for i in range(len(self.tokens) - 2)}


def check_edit(edit: dict, src: SourceIndex):
    """Return (ok, reason). Validates an edit against the source without the LLM."""
    find, replace = edit["find"], edit["replace"]
    if find.strip() == replace.strip():
        return False, "no-op"
    nf, nr = len(find.split()), len(replace.split())
    if nf > MAX_FIND_WORDS:
        return False, f"span too large ({nf} words)"
    if nr > nf + MAX_GROWTH_WORDS:
        return False, f"adds too much text ({nf}->{nr} words)"
    if "\n" in replace and "\n" not in find:
        return False, "introduces a line break"
    if "\n" in find.strip():
        return False, "spans several lines"
    new = _new_tokens(find, replace)
    removed = nf - nr
    if not new and removed > MAX_DELETE_WORDS:
        return False, f"deletes too much ({removed} words)"
    if not new:
        return True, "deletion/shortening"
    found = [t for t in new if t in src.token_set]
    if len(found) == len(new):
        return True, "new tokens found in source"
    # Allow partial support (e.g. "Narendra Modi" when the source only says "PM Modi").
    if len(new) >= 2 and len(found) * 2 >= len(new):
        return True, "most new tokens found in source"
    if _evidence_in_source(edit.get("evidence", ""), src.tokens, src.trigrams):
        return True, "evidence found in source"
    missing = [t for t in new if t not in src.token_set]
    return False, f"unsupported by source (missing: {' '.join(missing[:6])})"


# ---------------------------------------------------------------------------
# Applying edits
# ---------------------------------------------------------------------------

def _tidy(text: str, lo: int, hi: int) -> str:
    """Fix spacing/punctuation artefacts left by a deletion, only near the edited span."""
    lo, hi = max(0, lo - 3), min(len(text), hi + 3)
    window = text[lo:hi]
    fixed = re.sub(r"[ \t]{2,}", " ", window)
    fixed = re.sub(r"[ \t]+([,.;:!?)])", r"\1", fixed)
    fixed = re.sub(r",\s*([.;:!?])", r"\1", fixed)
    fixed = re.sub(r",,", ",", fixed)
    fixed = re.sub(r"(?<!\.)\.\.(?!\.)", ".", fixed)
    fixed = re.sub(r"\(\s*\)", "", fixed)
    return text[:lo] + fixed + text[hi:]


def _is_whole_line(text: str, s: int, t: int) -> bool:
    line_start = text.rfind("\n", 0, s) + 1
    line_end = text.find("\n", t)
    line_end = len(text) if line_end < 0 else line_end
    return not text[line_start:s].strip() and not text[t:line_end].strip()


def _is_whole_sentence(text: str, s: int, t: int) -> bool:
    """True if [s, t) covers one or more complete sentences (deleting those is a rewrite, not a fix)."""
    before = text[:s].rstrip(" \t")
    starts_sentence = not before or before[-1] in ".!?\n\"'\u201d"
    span = text[s:t].rstrip()
    ends_sentence = bool(span) and span[-1] in ".!?\"'\u201d"
    return starts_sentence and ends_sentence and len(span.split()) >= 3


def _keep_original_chars(find: str, original: str, replace: str) -> str:
    """When `find` matched fuzzily (other quote/dash style), keep the article's own characters in the
    unchanged prefix/suffix of the replacement so quotes and dashes are not silently restyled."""
    if original == find or len(original) != len(find):
        return replace
    p = 0
    while p < min(len(find), len(replace)) and find[p] == replace[p]:
        p += 1
    q = 0
    while q < min(len(find), len(replace)) - p and find[-1 - q] == replace[-1 - q]:
        q += 1
    mid = replace[p:len(replace) - q]
    for a, b in list(_QUOTES.items()) + list(_DASHES.items()):
        if a in original and b in mid:
            mid = mid.replace(b, a)
    return original[:p] + mid + (original[len(original) - q:] if q else "")


def apply_edits(text: str, edits: list, src: SourceIndex, budget: "ChangeBudget" = None):
    """Validate and apply edits in order. Returns (new_text, log)."""
    log = []
    for e in edits:
        find = e.get("find") or ""
        replace = e.get("replace") if e.get("replace") is not None else ""
        entry = {"find": find, "replace": replace, "evidence": e.get("evidence", ""),
                 "reason": e.get("reason", "")}
        if not isinstance(find, str) or not isinstance(replace, str) or not find.strip():
            entry["status"] = "rejected: malformed"
            log.append(entry)
            continue
        ok, why = check_edit({**e, "find": find, "replace": replace}, src)
        if not ok:
            entry["status"] = f"rejected: {why}"
            log.append(entry)
            continue
        spans = locate(text, find)
        if not spans:
            entry["status"] = "rejected: find text not in article"
            log.append(entry)
            continue
        if len(spans) > MAX_REPEAT:
            entry["status"] = f"rejected: ambiguous ({len(spans)} occurrences)"
            log.append(entry)
            continue
        if not replace.strip() and any(_is_whole_line(text, s, t) or _is_whole_sentence(text, s, t)
                                       for s, t in spans):
            entry["status"] = "rejected: deletes a whole line/heading/sentence"
            log.append(entry)
            continue
        if budget is not None and not budget.take(find, replace, len(spans)):
            entry["status"] = "rejected: article change budget exhausted"
            log.append(entry)
            continue
        # Keep surrounding whitespace of a fuzzy match identical to the original.
        for s, t in sorted(spans, reverse=True):
            original = text[s:t]
            new = _keep_original_chars(find, original, replace)
            text = text[:s] + new + text[t:]
            if len(new.split()) < len(original.split()):
                text = _tidy(text, s, s + len(new))
        entry["status"] = f"applied ({why})" + (f" x{len(spans)}" if len(spans) > 1 else "")
        log.append(entry)
    return text, log
