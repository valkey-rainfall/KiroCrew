"""Safe queued session injection for trusted internal callers.

Provides a gateway primitive that lets a trusted local/internal process
submit a message to an EXISTING dashboard session by exact session key.

Semantics:
- If the session is idle, start the next turn through the same path as a
  user message (``spawn_guarded_turn`` + ``_run_chat``).
- If the session has an active turn, enqueue FIFO and let
  ``_start_next_queued_turn`` drain it after the active turn completes.
  NEVER interrupt, cancel, reset, or release the active session.
- Deduplicate on a caller-supplied opaque ``delivery_key`` so retries /
  redeliveries do not create duplicate turns.
- Return explicit machine-readable statuses: ``started``, ``queued``,
  ``duplicate``, ``session_not_found``.

Authentication: X-Internal-Secret only (loopback + local secret). This
endpoint is added to ``_STRICT_INTERNAL_API_PATHS`` in ``server.py``.

This module is independent of ``feature/hook-completion-callback``. It
exports a ``SESSION_INJECT_RESULT_HOOK`` event name that a future
completion callback feature can subscribe to without coupling the two
branches.
"""

from __future__ import annotations

import collections
import logging
import time
from datetime import datetime, timezone
from typing import Any

from aiohttp import web

from kiro_crew.dashboard.state import DashboardState
from kiro_crew.security import redact_credentials, redact_exfiltration_urls
from kiro_crew.validation import sanitize_string

logger = logging.getLogger(__name__)

# ── Constants ──

# Maximum message size (bytes of the string, not the body).
INJECT_MESSAGE_MAX_LEN = 50_000

# Maximum items in the per-session queue before overflow rejection.
# Matches the existing slot queue contract (capped at 50 rows per AGENTS.md).
INJECT_QUEUE_DEPTH_MAX = 50

# Maximum body size for the endpoint (compact JSON envelope only).
INJECT_BODY_MAX_BYTES = 128 * 1024

# Dedupe window: delivery keys older than this are evicted.
_DEDUPE_TTL_SECS = 3600  # 1 hour

# Maximum number of delivery keys tracked across all sessions.
_DEDUPE_MAX_ENTRIES = 4096

# ── Event name for composition with completion-callback ──

# A completion-callback feature can subscribe to this event name to learn
# when an injected turn finishes. The event carries the session_key and
# delivery_key so the caller can correlate. This module does NOT emit the
# event — that is the callback feature's responsibility, wired at the
# turn-completion seam in _run_chat or a done-callback on the turn task.
SESSION_INJECT_RESULT_HOOK = "session_inject.turn_complete"

# ── Dedupe store ──

# OrderedDict keyed by delivery_key -> {status, session_key, ts}
# Oldest entries evicted when size exceeds _DEDUPE_MAX_ENTRIES or TTL.
_dedupe_registry: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()


def _dedupe_prune() -> None:
    """Evict expired entries from the dedupe registry."""
    cutoff = time.monotonic() - _DEDUPE_TTL_SECS
    while _dedupe_registry:
        key, entry = next(iter(_dedupe_registry.items()))
        if entry["_mono"] > cutoff:
            break
        _dedupe_registry.pop(key)
    # Hard cap
    while len(_dedupe_registry) > _DEDUPE_MAX_ENTRIES:
        _dedupe_registry.popitem(last=False)


def _dedupe_check(delivery_key: str) -> dict[str, Any] | None:
    """Return the prior result for *delivery_key*, or None if unseen."""
    _dedupe_prune()
    entry = _dedupe_registry.get(delivery_key)
    if entry is None:
        return None
    # Refresh position (LRU)
    _dedupe_registry.move_to_end(delivery_key)
    return entry


def _dedupe_record(delivery_key: str, status: str, session_key: str) -> None:
    """Record a delivery_key -> status mapping."""
    _dedupe_registry[delivery_key] = {
        "status": status,
        "session_key": session_key,
        "_mono": time.monotonic(),
    }
    _dedupe_prune()


def reset_dedupe() -> None:
    """Clear the dedupe registry. Test-only."""
    _dedupe_registry.clear()


# ── SEL helper ──


def _sel():
    """Late-binding SEL for test monkeypatch compatibility."""
    import kiro_crew.dashboard.handlers as _pkg

    return _pkg.sel()


# ── Handler ──


async def api_session_inject(request: web.Request) -> web.Response:
    """POST /api/internal/session-inject — inject a message into an existing session.

    Request body (JSON):
        session_key (str, required): exact dashboard session key to target.
        message (str, required): the text to inject.
        delivery_key (str, required): caller-supplied opaque idempotency key.
        source_tag (str, optional): provenance label (e.g. "bus:rimuru",
            "cron:heartbeat"). Defaults to "internal".

    Response body (JSON):
        status (str): one of "started", "queued", "duplicate",
            "session_not_found", "queue_full", "error".
        session_key (str): echoed back.
        delivery_key (str): echoed back.
        queue_depth (int): current queue depth after this operation (when
            applicable).
        original_status (str): for duplicates, the status of the original
            delivery.

    Errors:
        400: missing/invalid fields, message too long
        404: session_not_found (no slot with that key)
        409: duplicate (delivery_key already processed)
        429: queue_full (queue depth exceeds INJECT_QUEUE_DEPTH_MAX)
        500: unexpected internal error
    """
    state: DashboardState = request.app["state"]

    # ── Parse body ──
    try:
        body = await request.json()
    except Exception:
        return web.json_response(
            {"error": "invalid JSON", "code": "invalid_json"},
            status=400,
        )
    if not isinstance(body, dict):
        return web.json_response(
            {"error": "body must be a JSON object", "code": "invalid_json"},
            status=400,
        )

    session_key = body.get("session_key", "")
    if not isinstance(session_key, str) or not session_key.strip():
        return web.json_response(
            {"error": "session_key is required", "code": "session_key_required"},
            status=400,
        )
    session_key = session_key.strip()

    raw_message = body.get("message", "")
    if not isinstance(raw_message, str):
        return web.json_response(
            {"error": "message must be a string", "code": "message_not_a_string"},
            status=400,
        )
    message = raw_message.strip()
    if not message:
        return web.json_response(
            {"error": "message is required", "code": "message_required"},
            status=400,
        )
    if len(message) > INJECT_MESSAGE_MAX_LEN:
        return web.json_response(
            {
                "error": f"message exceeds {INJECT_MESSAGE_MAX_LEN} chars",
                "code": "message_too_long",
            },
            status=400,
        )

    delivery_key = body.get("delivery_key", "")
    if not isinstance(delivery_key, str) or not delivery_key.strip():
        return web.json_response(
            {"error": "delivery_key is required", "code": "delivery_key_required"},
            status=400,
        )
    delivery_key = delivery_key.strip()
    if len(delivery_key) > 256:
        return web.json_response(
            {"error": "delivery_key exceeds 256 chars", "code": "delivery_key_too_long"},
            status=400,
        )

    source_tag = sanitize_string(str(body.get("source_tag", "internal")))[:128]

    # ── Dedupe check ──
    prior = _dedupe_check(delivery_key)
    if prior is not None:
        _sel().log_api_access(
            caller="internal",
            operation="session_inject",
            outcome="duplicate",
            source="internal",
            resources=f"session={session_key};delivery_key={delivery_key}",
        )
        return web.json_response(
            {
                "status": "duplicate",
                "session_key": session_key,
                "delivery_key": delivery_key,
                "original_status": prior["status"],
            },
            status=409,
        )

    # ── Find the target slot ──
    slot = state.get_slot(session_key)
    if slot is None:
        _dedupe_record(delivery_key, "session_not_found", session_key)
        _sel().log_api_access(
            caller="internal",
            operation="session_inject",
            outcome="not_found",
            source="internal",
            resources=f"session={session_key};delivery_key={delivery_key}",
        )
        return web.json_response(
            {
                "status": "session_not_found",
                "session_key": session_key,
                "delivery_key": delivery_key,
            },
            status=404,
        )

    # ── Queue overflow check ──
    if slot.queue_depth >= INJECT_QUEUE_DEPTH_MAX:
        _sel().log_api_access(
            caller="internal",
            operation="session_inject",
            outcome="queue_full",
            source="internal",
            resources=f"session={session_key};delivery_key={delivery_key};depth={slot.queue_depth}",
        )
        return web.json_response(
            {
                "status": "queue_full",
                "session_key": session_key,
                "delivery_key": delivery_key,
                "queue_depth": slot.queue_depth,
            },
            status=429,
        )

    # ── Redact for safety ──
    safe_message, _ = redact_exfiltration_urls(message)
    safe_message, _ = redact_credentials(safe_message)

    # ── Dispatch: idle → start turn, busy → enqueue ──
    if slot.running:
        # Session has an active turn — enqueue FIFO. The existing
        # _start_next_queued_turn drains this after the turn completes.
        qid = slot.queue_append(
            message,
            kind="session_inject",
            meta={
                "source_tag": source_tag,
                "delivery_key": delivery_key,
                "injected_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        _dedupe_record(delivery_key, "queued", session_key)

        # Broadcast the queued message to WS so the dashboard shows it.
        state.broadcast_ws(
            "queue_push",
            {
                "slot": slot.key,
                "content": safe_message[:500],
                "ts": datetime.now(timezone.utc).isoformat(),
                "queue_id": qid,
            },
        )

        _sel().log_api_access(
            caller="internal",
            operation="session_inject",
            outcome="queued",
            source="internal",
            resources=f"session={session_key};delivery_key={delivery_key};queue_id={qid}",
        )
        logger.info(
            "Session inject queued: session=%s delivery_key=%s source=%s depth=%d",
            session_key,
            delivery_key,
            source_tag,
            slot.queue_depth,
        )
        return web.json_response(
            {
                "status": "queued",
                "session_key": session_key,
                "delivery_key": delivery_key,
                "queue_depth": slot.queue_depth,
            },
        )

    # Session is idle — start a turn using the same primitives as user messages.
    try:
        from kiro_crew.dashboard.chat_runner import _run_chat
        from kiro_crew.dashboard.turn_dispatch import spawn_guarded_turn

        # Append user row so the agent sees the message in context.
        # Tag it as an injected message, not a user-typed one.
        slot.append(
            "user",
            message,
            "msg msg-u",
            meta={
                "source_tag": source_tag,
                "delivery_key": delivery_key,
                "injected": True,
            },
        )

        task = spawn_guarded_turn(
            state,
            slot,
            state.run_background_turn(
                slot,
                _run_chat(
                    state,
                    slot,
                    message,
                    _directive_user_origin=False,
                ),
            ),
        )
        slot.task = task
        state.push_slots_update()

        _dedupe_record(delivery_key, "started", session_key)

        _sel().log_api_access(
            caller="internal",
            operation="session_inject",
            outcome="started",
            source="internal",
            resources=f"session={session_key};delivery_key={delivery_key}",
        )
        logger.info(
            "Session inject started: session=%s delivery_key=%s source=%s",
            session_key,
            delivery_key,
            source_tag,
        )
        return web.json_response(
            {
                "status": "started",
                "session_key": session_key,
                "delivery_key": delivery_key,
                "queue_depth": slot.queue_depth,
            },
        )
    except Exception:
        logger.exception(
            "Session inject failed to start turn: session=%s delivery_key=%s",
            session_key,
            delivery_key,
        )
        return web.json_response(
            {
                "status": "error",
                "session_key": session_key,
                "delivery_key": delivery_key,
                "error": "failed to start turn",
            },
            status=500,
        )
