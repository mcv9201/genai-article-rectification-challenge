"""Thin LiteLLM wrapper: retries, JSON parsing, on-disk cache and token accounting.

The cache is keyed by a hash of (model, messages, params), so re-running unchanged prompts during
development costs nothing. Set LLM_CACHE=0 to disable it.
"""

import hashlib
import warnings
import json
import os
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*")
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

CACHE_DIR = Path(os.getenv("LLM_CACHE_DIR", ".cache/llm"))
CACHE_ENABLED = os.getenv("LLM_CACHE", "1") != "0"
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "medium")
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "8"))

_lock = threading.Lock()
USAGE = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}


class LLMError(RuntimeError):
    pass


def _record(usage: dict, cost: float, cached: bool):
    with _lock:
        if cached:
            USAGE["cache_hits"] += 1
            return
        USAGE["calls"] += 1
        USAGE["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
        USAGE["completion_tokens"] += usage.get("completion_tokens", 0) or 0
        USAGE["cost_usd"] += cost or 0.0


def _cache_key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def chat(messages, *, json_mode=True, reasoning_effort=None, max_tokens=12000, tag="", sample=0) -> dict:
    """Call the model and return {"content": str, "usage": {...}, "cached": bool}."""
    from litellm import completion  # imported lazily so offline tools don't need litellm

    model = os.getenv("LLM_MODEL_NAME")
    if not model:
        raise LLMError("LLM_MODEL_NAME is not set (see env.example)")
    effort = reasoning_effort or REASONING_EFFORT
    payload = {"model": model, "messages": messages, "json_mode": json_mode,
               "effort": effort, "max_tokens": max_tokens}
    if sample:
        payload["sample"] = sample  # independent sample of the same prompt (separate cache entry)
    key = _cache_key(payload)
    cache_file = CACHE_DIR / f"{key}.json"
    if CACHE_ENABLED and cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        _record(data.get("usage", {}), 0.0, cached=True)
        data["cached"] = True
        return data

    kwargs = dict(
        model=model,
        messages=messages,
        api_key=os.getenv("LLM_API_KEY"),
        api_base=os.getenv("LLM_API_BASE"),
        max_tokens=max_tokens,
        timeout=240,
        extra_body={"reasoning_effort": effort},
    )
    use_json = json_mode
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            else:
                kwargs.pop("response_format", None)
            resp = completion(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            usage = {}
            if getattr(resp, "usage", None):
                usage = {"prompt_tokens": resp.usage.prompt_tokens,
                         "completion_tokens": resp.usage.completion_tokens}
            cost = 0.0
            try:
                cost = float((resp._hidden_params or {}).get("response_cost") or 0.0)
            except Exception:
                pass
            if not content:
                raise LLMError("empty response")
            _record(usage, cost, cached=False)
            data = {"content": content, "usage": usage, "cost": cost, "tag": tag}
            if CACHE_ENABLED:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            data["cached"] = False
            return data
        except Exception as e:  # network errors, rate limits, provider errors
            last_err = e
            msg = str(e).lower()
            if "request too large" in msg or "reduce your message size" in msg:
                break  # retrying cannot help: the request exceeds the provider's per-minute token cap
            if use_json and ("response_format" in msg or "failed to validate" in msg or "json_validate" in msg
                             or ("json" in msg and "support" in msg)):
                use_json = False  # provider rejects JSON mode: fall back to plain text + parsing
                continue
            # Honour the provider's "try again in Xs" hint on rate limits; otherwise back off exponentially.
            hint = re.search(r"try again in ([\d.]+)\s*s", msg)
            wait = float(hint.group(1)) + 1.0 if hint else min(60, 4 * 2 ** attempt)
            time.sleep(min(wait, 90))
    raise LLMError(f"LLM call failed: {str(last_err)[:300]}")


def parse_json(content: str):
    """Parse a JSON object from model output, tolerating code fences and surrounding prose."""
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    raise LLMError(f"could not parse JSON from model output: {content[:200]!r}")
