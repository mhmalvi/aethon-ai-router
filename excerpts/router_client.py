"""Gateway client: backend attribution, output validation, escalation, fail-closed copy.

Excerpt from the private module ``aethon_ai``. Sanitized and trimmed:
  * kept: header-based backend attribution, ``chat()`` with an injectable
    transport, ``classify()`` menu validation + cloud escalation, ``extract()``
    JSON validation + escalation, and ``brand_copy()``'s fail-closed contract;
  * removed: the in-house A25 classifier leg and opt-out safety regex, embed /
    rerank / vision / OCR helpers, the JSONL usage counter and its CLI, the
    decision-API client, Langfuse notes, internal URLs and the gateway key
    (read from ``$LLM_API_KEY`` here).
  * renamed: gateway aliases are spelled ``task.<class>`` here; production
    uses a hyphen after ``task``.

Stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task_policy import BrandCopyUnavailable, resolve  # noqa: E402

# Ledger is optional and never fatal: instrumentation must not break a pipeline.
try:
    import usage_ledger
except Exception:  # noqa: BLE001
    usage_ledger = None

ROUTER = os.environ.get("LLM_ROUTER_URL", "http://localhost:4000/v1")
ROUTER_KEY = os.environ.get("LLM_API_KEY", "")

#: Explicit escalation target when a local answer fails validation. Must match
#: a model_name in the gateway config (a cheap cloud model).
CLOUD_ALIAS = "cloud-mechanical"

# ── BACKEND ATTRIBUTION ─────────────────────────────────────────────────────
#
# The response BODY's ``model`` field does not reliably say which backend
# answered. Measured live: on a router fallback (local server stopped) the
# gateway sometimes returns the ALIAS in body["model"], so a paid cloud call was
# logged as "local | task.classify | $0.00" -- the metric was wrong exactly
# when the local server was down. The RESPONSE HEADER below carries the
# resolved deployment and is fallback-aware. Missing header => UNKNOWN, never
# guessed: a metric that admits uncertainty beats one that lies.

RESOLVED_MODEL_HEADER = "x-litellm-model-name"
FALLBACK_COUNT_HEADER = "x-litellm-attempted-fallbacks"

LOCAL_BACKEND = "local"
CLOUD_BACKEND = "cloud"
UNKNOWN_BACKEND = "unknown"
UNKNOWN_SERVICE = "unknown-backend"

_LOCAL_PROVIDER_PREFIXES = ("ollama/", "ollama_chat/")


def _http_post_json(url, payload, timeout, headers):
    """POST JSON and return ``(decoded_body, lowercased_response_headers)``."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        response_headers = {str(k).lower(): v for k, v in resp.headers.items()}
    return body, response_headers


def _split_response(result):
    """Normalise a transport result into ``(body, lowercased_headers)``.

    A bare body (no headers) means "no attribution signal", which downstream
    becomes ``UNKNOWN_BACKEND`` rather than a guess.
    """
    if isinstance(result, tuple) and len(result) == 2:
        body, raw = result
        headers = {str(k).lower(): v for k, v in raw.items()} \
            if isinstance(raw, dict) else {}
        return body, headers
    return result, {}


def backend_of(headers):
    """Decide which backend served a request from the gateway's response headers.

    Args:
        headers: response headers with lowercased keys.

    Returns:
        ``(backend, resolved_model)``; ``(UNKNOWN_BACKEND, "")`` when the header
        is missing or blank. Never guesses.
    """
    resolved = (headers or {}).get(RESOLVED_MODEL_HEADER)
    if not isinstance(resolved, str) or not resolved.strip():
        return UNKNOWN_BACKEND, ""
    resolved = resolved.strip()
    if resolved.startswith(_LOCAL_PROVIDER_PREFIXES):
        return LOCAL_BACKEND, resolved
    return CLOUD_BACKEND, resolved


def _log(alias, usage, *, backend, resolved_model, task):
    """Record one call in the cost ledger, attributed by BACKEND. Never raises.

    ``model`` stays the alias for local rows, but becomes the REAL cloud model
    id for cloud rows so the price table can cost it (the alias would cost $0).
    """
    if usage_ledger is None:
        return
    try:
        if backend == LOCAL_BACKEND:
            service, model_id = "local", alias
        elif backend == CLOUD_BACKEND:
            provider, _, bare = resolved_model.partition("/")
            service, model_id = provider or "cloud", bare or resolved_model
        else:
            service, model_id = UNKNOWN_SERVICE, alias
        usage_ledger.log_tokens(
            service, model_id, usage_ledger.caller_script(),
            in_tokens=(usage or {}).get("prompt_tokens", 0),
            out_tokens=(usage or {}).get("completion_tokens", 0),
            meta={"alias": alias, "task": task, "backend": backend,
                  "resolved_model": resolved_model})
    except Exception:  # noqa: BLE001
        pass


def chat(task, prompt, *, alias=None, transport=None, provenance=None, system=None):
    """Send one prompt through the gateway for a task class.

    Args:
        task:       task-class name (see task_policy.TASK_CLASSES).
        prompt:     the user prompt.
        alias:      override the resolved alias (used for cloud escalation).
        transport:  injectable ``(url, payload, timeout, headers) -> body`` or
                    ``-> (body, headers)``; defaults to a real HTTP POST.
        provenance: optional dict filled IN PLACE with which backend served it.
        system:     optional system message (classify/extract carry their menu).

    Returns:
        ``(text, served_by)``.

    Raises:
        UnknownTaskClass: unknown ``task``.
        ValueError: a 200 with no usable assistant text. A 200 with no text must
            never be mistaken for a genuine empty answer.
    """
    spec = resolve(task)
    send = transport or _http_post_json
    model = alias or spec.alias
    messages = [{"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    payload = {"model": model, "messages": messages, "temperature": 0}
    raw = send(f"{ROUTER}/chat/completions", payload, spec.timeout,
               {"Authorization": f"Bearer {ROUTER_KEY}",
                "Content-Type": "application/json"})
    data, resp_headers = _split_response(raw)
    backend, resolved_model = backend_of(resp_headers)
    if provenance is not None:
        provenance.clear()
        provenance.update({"backend": backend, "resolved_model": resolved_model,
                           "alias": model, "task": task,
                           "escalated": alias is not None,
                           "fallbacks": resp_headers.get(FALLBACK_COUNT_HEADER)})
    choices = data.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"chat: no usable assistant text for alias {model!r}")
    _log(model, data.get("usage"), backend=backend,
         resolved_model=resolved_model, task=task)
    return content, data.get("model") or model


def _normalize_classify_token(value):
    """Normalise one classify answer/menu item for comparison.

    Small local models answer correctly but chattily -- ``'Yes.'`` instead of
    ``'yes'``. Without this, every classify escalated to the cloud (and the unit
    tests passed because the test double was politer than the real model).
    Only the edges are touched: whitespace, case, surrounding quotes/backticks,
    trailing sentence punctuation.
    """
    s = str(value).strip().lower()
    s = s.strip("'\"`")
    s = s.rstrip(".!,;:")
    return s.strip()


def menu_instruction(allowed):
    """System message that pins a classifier to its menu."""
    labels = ", ".join(str(a) for a in allowed)
    return (f"You are a classifier. Answer with exactly one of these labels: {labels}. "
            "Reply with the label only, nothing else: no punctuation, no explanation.")


def classify(prompt, allowed=None, *, transport=None, provenance=None):
    """Label / route a piece of text; escalate off-menu answers to the cloud.

    A 3B model does not fail by erroring, it fails by answering off-menu
    ("Well, it depends..."). Returns the CANONICAL menu value (the caller's own
    spelling), or the raw text when ``allowed`` is None.

    Raises:
        ValueError: both the local and the cloud answer were off-menu.
    """
    if allowed is None:
        text, _ = chat("classify", prompt, transport=transport, provenance=provenance)
        return text
    allowed = list(allowed)
    system = menu_instruction(allowed)
    menu = {}
    for a in allowed:
        menu.setdefault(_normalize_classify_token(a), a)
    answer, _ = chat("classify", prompt, transport=transport,
                     provenance=provenance, system=system)
    key = _normalize_classify_token(answer)
    if key in menu:
        return menu[key]
    answer, _ = chat("classify", prompt, alias=CLOUD_ALIAS, transport=transport,
                     provenance=provenance, system=system)
    key = _normalize_classify_token(answer)
    if key not in menu:
        raise ValueError(
            f"classify failed validation locally and in the cloud; "
            f"got {key!r}, allowed {sorted(menu)}")
    return menu[key]


def _parse_json_object(text, required_keys):
    """Return a dict from ``text`` if it parses and has the required keys, else None."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        # Small models habitually wrap JSON in markdown fences.
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("```", 1)[0]
    try:
        parsed = json.loads(cleaned.strip())
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict) or any(k not in parsed for k in required_keys):
        return None
    return parsed


def extract(prompt, required_keys=(), *, transport=None, provenance=None):
    """Pull structured JSON out of text. One local retry, then cloud.

    Local output is never returned unvalidated: it must parse as a JSON object
    and contain every key in ``required_keys``.

    Raises:
        ValueError: if even the cloud answer fails validation.
    """
    for _ in range(2):
        text, _ = chat("extract", prompt, transport=transport, provenance=provenance)
        parsed = _parse_json_object(text, required_keys)
        if parsed is not None:
            return parsed
    text, _ = chat("extract", prompt, alias=CLOUD_ALIAS, transport=transport,
                   provenance=provenance)
    parsed = _parse_json_object(text, required_keys)
    if parsed is None:
        raise ValueError(
            f"extract failed validation locally and in the cloud; required {list(required_keys)}")
    return parsed


def brand_copy(prompt, *, transport=None, claude=None):
    """Produce customer- or employer-facing text. Cloud only, fails closed.

    There is no LOCAL fallback by design: shipping degraded copy under the
    user's name is worse than failing. When the whole gateway chain fails, a
    headless Claude CLI call (``claude``) may write it instead -- that is not a
    degradation. If that fails too, raise.

    Args:
        prompt:    the copy brief.
        transport: injectable gateway transport.
        claude:    ``prompt -> text`` rescue outside the gateway, or None.

    Raises:
        BrandCopyUnavailable: the cloud chain and the rescue both failed.
    """
    try:
        text, _ = chat("brand_copy", prompt, transport=transport)
        return text
    except Exception as exc:  # noqa: BLE001
        failure = exc
    if claude is None:
        raise BrandCopyUnavailable(str(failure)) from failure
    try:
        text = claude(prompt)
    except Exception as exc:  # noqa: BLE001
        raise BrandCopyUnavailable(f"{failure}; claude: {exc}") from exc
    if not (text or "").strip():
        raise BrandCopyUnavailable(f"{failure}; claude: empty answer")
    return text
