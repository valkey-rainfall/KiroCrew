"""Shared completion-callback transport for trusted internal callers.

Extracted from the webhook hook handler so both ``hooks.py`` and
``session_inject.py`` can fire loopback-only completion callbacks with
identical security, redaction, and best-effort isolation guarantees.

Security contract:
- URL must be ``http`` scheme on loopback (``127.0.0.1``, ``localhost``,
  ``::1``).  HTTPS and non-loopback are rejected at validation AND
  re-checked defense-in-depth before every POST.
- HTTP redirects are blocked: a loopback server that 302s externally
  must not leak the payload or auth header off-host.
- Result text is truncated to a bounded UTF-8 byte envelope.
- The POST runs in a thread (``asyncio.to_thread``) so it cannot block
  the event loop.
- Any failure is logged and never escapes into the turn lifecycle.
- Callback URL, token, and context are never persisted to transcript,
  session snapshots, logs, WS frames, or SEL resources.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# ── Constants ──

# Maximum result bytes sent in a completion callback payload.
CALLBACK_RESULT_MAX_BYTES = 65_536

# HTTP timeout for the completion callback POST.
CALLBACK_TIMEOUT_SECS = 5

# Loopback hostnames accepted by the callback URL validator.
_LOOPBACK_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))


# ── Redirect blocker ──


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block all HTTP redirects.

    ``urllib.request.urlopen`` follows 3xx redirects by default, so a
    loopback callback URL could 302 to a non-loopback destination and
    defeat the security boundary.  Raising on any redirect is simpler
    and more robust than re-validating each hop.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"redirect to {newurl} blocked by policy",
            headers,
            fp,
        )


# ── UTF-8 truncation ──


def truncate_utf8(text: str, max_bytes: int) -> str:
    """Truncate *text* so its UTF-8 encoding is at most *max_bytes*.

    Always returns a valid Python string (no partial code-point at the
    boundary).  Pure-ASCII fast path avoids the encode/decode round-trip.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


# ── Validation ──


def validate_callback_url(url: str) -> str | None:
    """Validate that *url* is ``http`` on a loopback host.

    Returns ``None`` on success, or an error message string on failure.
    """
    try:
        parsed = urlparse(url)
    except Exception:
        return "invalid callbackUrl"
    if parsed.scheme != "http" or parsed.hostname not in _LOOPBACK_HOSTS:
        return "callbackUrl must be http on loopback"
    return None


# ── Synchronous POST (runs in a thread) ──


def post_completion_callback(
    url: str,
    token: str | None,
    context: str | None,
    session_key: str,
    outcome: str,
    result_text: str,
) -> None:
    """POST the finished turn's outcome to a loopback callback URL.

    Best-effort by design: any failure is logged by the caller and never
    affects the turn.  Runs via ``asyncio.to_thread`` so it cannot block
    the event loop.

    Defense-in-depth: re-checks scheme AND loopback even though the
    caller validated at request time.
    """
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError("callbackUrl must be http on loopback")

    payload = json.dumps(
        {
            "sessionKey": session_key,
            "outcome": outcome,
            "resultText": truncate_utf8(result_text, CALLBACK_RESULT_MAX_BYTES),
            "callbackContext": context,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    req = urllib.request.Request(url, data=payload, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")

    opener = urllib.request.build_opener(_NoRedirectHandler)
    with opener.open(req, timeout=CALLBACK_TIMEOUT_SECS) as resp:
        resp.read(64)
