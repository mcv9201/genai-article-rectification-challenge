"""Input cleanup: separate the article body from the trailing annotation block."""

import json
import re

ANNOTATION_MARKER = "**Error Annotations:**"
# Matches "**Error Annotations:**", "## Error Annotations:" and similar variants on their own line.
_MARKER_RE = re.compile(r"^[ \t]*(?:#+[ \t]*|\*\*)?Error Annotations:?(?:\*\*)?[ \t]*:?[ \t]*$",
                        re.IGNORECASE | re.MULTILINE)


def _marker_span(text: str):
    """Return (start, end) of the annotation marker, or None. Falls back to a mid-line marker."""
    m = _MARKER_RE.search(text)
    if m:
        return m.start(), m.end()
    idx = text.find(ANNOTATION_MARKER)
    return (idx, idx + len(ANNOTATION_MARKER)) if idx >= 0 else None


def strip_annotations(text: str) -> str:
    """Return the article body without the trailing `**Error Annotations:**` block.

    The human references end with no trailing whitespace, so the body is right-stripped.
    """
    span = _marker_span(text)
    body = text if span is None else text[:span[0]]
    return body.rstrip()


def parse_annotations(text: str):
    """Parse the annotation JSON list. Used only by evaluate.py, never by the pipeline.

    Returns a list of dicts, or None if the article has no annotation block.
    Some blocks are malformed (escaped quotes such as \\" around values), so parsing is lenient.
    """
    span = _marker_span(text)
    if span is None:
        return None
    raw = text[span[1]:].strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw).strip()
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    blob = m.group(0)
    for candidate in (blob, blob.replace('\\"', '"')):
        try:
            data = json.loads(candidate)
            return [d for d in data if isinstance(d, dict)]
        except json.JSONDecodeError:
            continue
    # Last resort: pull out "error" / "correction" pairs with a regex.
    out = []
    for em in re.finditer(r'"error":\s*\\?"(.*?)\\?",\s*"correction":\s*\\?"(.*?)\\?",', blob, re.S):
        out.append({"error": em.group(1), "correction": em.group(2)})
    return out
