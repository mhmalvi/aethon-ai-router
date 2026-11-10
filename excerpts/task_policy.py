"""Task-class policy table: call sites name the KIND of work, never the vendor.

Excerpt from the private module ``aethon_ai`` (the routing spine every pipeline
on the server imports). Sanitized and trimmed:
  * kept: the frozen ``TaskClass`` record, the policy table with its timeout
    rationale, and the strict ``resolve()`` lookup;
  * removed: HTTP transport, the A25 in-house classifier leg, the Jev decision
    client, the usage CLI, and internal paths/URLs.
  * renamed: gateway aliases are spelled ``task.<class>`` here; production
    uses a hyphen after ``task``.

Where the policy lives in the real system:
  * WHICH MODEL serves a class, and what it degrades to -> the LiteLLM gateway
    config (see ``litellm-config.example.yaml``)
  * HOW output is validated, and what happens when the gateway itself is
    unreachable -> ``router_client.py``

Pure standard library on purpose: pipelines each run in their own virtualenv
and this module must import cleanly inside all of them.
"""
from __future__ import annotations

from dataclasses import dataclass


class UnknownTaskClass(Exception):
    """Raised when a call site names a task class that has no policy."""


class BrandCopyUnavailable(Exception):
    """Raised when brand-facing copy cannot be produced by a cloud model.

    Deliberately NOT falling back to a local model: shipping degraded text under
    the user's name is worse than failing.
    """


@dataclass(frozen=True)
class TaskClass:
    """Routing policy for one kind of work.

    Attributes:
        alias:         gateway ``model_name`` this class resolves to (None when
                       the class bypasses the gateway entirely).
        primary:       ``"local"`` or ``"cloud"`` -- documents intent and is
                       asserted by tests; the actual first hop is whatever the
                       alias points at in the gateway config.
        timeout:       seconds before the client gives up on the gateway.
        local_allowed: False means a local model must never serve this class,
                       even as a degraded fallback.
    """

    alias: str | None
    primary: str
    timeout: float
    local_allowed: bool


# TIMEOUT / FAILOVER COUPLING (found by a chaos script):
#
# For every class whose gateway alias has a cloud fallback, the client hands
# ``spec.timeout`` to urllib as the socket timeout for ONE HTTP call to the
# gateway. If the local model server is down, the gateway does NOT fail
# instantly: it retries the dead local deployment (``num_retries``) BEFORE it
# starts the cloud fallback call. So the client-side timeout must comfortably
# exceed the gateway's own worst-case retry-then-fallback latency, or the
# client aborts with a raw TimeoutError before the cloud answer arrives.
#
# That is exactly what happened: classify's old 15 s timeout was ~0.8 s SHORTER
# than the measured ~15.8 s failover with num_retries: 2, so "local down ->
# cloud takes over" was false as shipped. Fixed on both sides: gateway
# num_retries 2 -> 1 plus per-model timeouts on the local legs, and the client
# timeouts below sized against the WORST latency ever observed, not the mean.
# If either side changes, re-run the chaos script before trusting either one.
TASK_CLASSES: dict[str, TaskClass] = {
    # 25 s: ~10-17 s of margin over every measured local-down failover
    # (worst observed 15.8 s cold / 8.7 s warm).
    "classify":   TaskClass("task.classify",   "local", 25,  True),
    # 35 s: same margin, plus headroom for extract()'s own up-to-2-local-attempt
    # retry loop, which pays the failover cost on each attempt.
    "extract":    TaskClass("task.extract",    "local", 35,  True),
    "embed":      TaskClass("task.embed",      "local", 120, True),
    # alias=None on purpose: rerank is served directly by a dedicated reranker
    # service, never through the gateway (an embedding model is not a reranker).
    "rerank":     TaskClass(None,              "local", 60,  True),
    # Vision inference is slow; 180 s already exceeds the measured failover.
    "vision":     TaskClass("task.vision",     "local", 180, True),
    "judgment":   TaskClass("task.judgment",   "cloud", 120, True),
    # Customer/employer-facing text: cloud only, fails closed.
    "brand_copy": TaskClass("task.brand-copy", "cloud", 180, False),
    # Cloud-first mechanical work for callers whose answers reach an employer.
    # The local 3B model broke JSON on real job data, so these never go local.
    # 130 s covers the worst chain: two attempts at (30 s + 12 s + 20 s) = 124 s.
    "extract_cloud": TaskClass("task.extract-cloud", "cloud", 130, False),
    "ocr":           TaskClass("task.ocr",           "cloud", 130, False),
}


def resolve(task: str) -> TaskClass:
    """Return the routing policy for ``task``.

    Args:
        task: task-class name, e.g. ``"classify"``.

    Returns:
        The :class:`TaskClass` policy record.

    Raises:
        UnknownTaskClass: if no policy is defined. Deliberately strict -- a typo
            must not silently fall through to an expensive default.
    """
    try:
        return TASK_CLASSES[task]
    except KeyError:
        raise UnknownTaskClass(
            f"unknown task class {task!r}; known: {sorted(TASK_CLASSES)}") from None
