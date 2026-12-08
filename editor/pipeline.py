"""End-to-end rectification of one article."""

import json
import os
from pathlib import Path

from . import llm
from .apply_edits import ChangeBudget, SourceIndex, apply_edits
from .preprocess import strip_annotations
from .prompts import DETECT_SECOND_PASS_NOTE, DETECT_SYSTEM, DETECT_USER

SECOND_PASS_THRESHOLD = int(os.getenv("SECOND_PASS_THRESHOLD", "8"))
DETECT_SAMPLES = int(os.getenv("DETECT_SAMPLES", "1"))  # independent detection samples, edits unioned
LOG_DIR = Path(os.getenv("RECTIFY_LOG_DIR", "logs"))


def propose_edits(article: str, source: str, fixed: list = None, tag: str = "", sample: int = 0):
    user = DETECT_USER.format(source=source.strip(), article=article)
    if fixed is not None:
        listing = "\n".join(f'- "{f}"' for f in fixed if f.strip()) or "- (none)"
        user += DETECT_SECOND_PASS_NOTE.format(fixed=listing)
    resp = llm.chat([{"role": "system", "content": DETECT_SYSTEM},
                     {"role": "user", "content": user}], tag=tag, sample=sample)
    data = llm.parse_json(resp["content"])
    edits = data.get("edits", []) if isinstance(data, dict) else data
    return [e for e in edits if isinstance(e, dict)], resp.get("usage", {})


def rectify(ai_text: str, source: str, article_id: str = "article") -> tuple:
    """Return (rectified_text, log). Never raises on LLM failure: falls back to the clean body."""
    body = strip_annotations(ai_text)
    log = {"article_id": article_id, "passes": [], "error": None}
    text = body
    src = SourceIndex(source)
    try:
        budget = ChangeBudget(body)
        done = []
        for k in range(max(1, DETECT_SAMPLES)):
            # Each sample sees the ORIGINAL article, so its edits are independent. Edits targeting an error
            # an earlier sample already fixed no longer match the text and are rejected, which dedupes them.
            try:
                edits, usage = propose_edits(body, source, tag=f"{article_id}:s{k}", sample=k)
            except Exception as e:
                if k == 0:
                    raise
                log["error"] = f"sample {k}: {type(e).__name__}: {e}"
                continue
            text, applied = apply_edits(text, edits, src, budget)
            log["passes"].append({"edits": applied, "usage": usage})
            done += [a for a in applied if a["status"].startswith("applied")]
        if len(done) >= SECOND_PASS_THRESHOLD:
            fixed = [a["replace"] for a in done]
            edits2, usage2 = propose_edits(text, source, fixed=fixed, tag=f"{article_id}:p2")
            edits2 = [e for e in edits2
                      if not any(len(f.strip()) >= 4 and (f in (e.get("find") or "") or (e.get("find") or "") in f) for f in fixed)]
            text, applied2 = apply_edits(text, edits2, src, budget)
            log["passes"].append({"edits": applied2, "usage": usage2})
    except Exception as e:  # keep whatever was applied so far; never crash the batch
        log["error"] = f"{type(e).__name__}: {e}"
    text = text.rstrip()
    if not text.strip():
        text, log["error"] = body, (log["error"] or "") + " | empty output, reverted"
    _write_log(article_id, log)
    return text, log


def _write_log(article_id: str, log: dict):
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / f"{article_id}.json").write_text(json.dumps(log, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    except OSError:
        pass
