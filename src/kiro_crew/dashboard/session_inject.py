"""Safe queued session injection for trusted internal callers.

Provides a gateway primitive that lets a trusted local/internal process
submit a message to an EXISTING dashboard session by exact session key.

Semantics:
- If the session is idle, enqueue then call ``_start_next_queued_turn`` —
  the same canonical drain path used by every other queue producer.
- If the session has an active turn, enqueue FIFO and let
  ``_start_next_queued_turn`` drain it after the active turn completes.
  NEVER interrupt, cancel, reset, or release the active session.
- Deduplicate on caller-supplied opaque ``delivery_key`` SCOPED TO the
  target ``session_key``.  A key is NOT consumed on session_not_found,
  queue_full, or error — a later retry may become valid.  A duplicate is
  returned as idempotent 2xx with the original status echoed.
- Return explicit machine-readable statuses: ``started``, ``queued``,
  ``duplicate``, ``session_not_found``, ``queue_full``.

Authentication: X-Internal-Secret only (loopback + local secret). This
endpoint is added to ``_STRICT_INTERNAL_API_PATHS`` in ``server.py``.

Completion callbacks: the caller may supply optional ``callbackUrl``,
``callbackToken``, and ``callbackContext`` fields.  When present, a
loopback-only POST fires exactly once after the injected message's
eventual ``_run_chat`` turn completes, times out, stops, or errors.
The callback closure is process-local on the queue entry and is lost
on gateway restart; the bus entry remains unacked and redelivers.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import time
from datetime import datetime, timezone
from typing import Any

from aiohttp import web

from kiro_crew.dashboard.chat_utils import EXTERNAL_INJECT_KIND
from kiro_crew.dashboard.state import DashboardState
from kiro_crew.security import redact_credentials, redact_exfiltration_urls
from kiro_crew.validation import sanitize_string

logger = logging.getLogger(__name__)

# ── Constants ──

# Maximum message size — measured in UTF-8 BYTES, not Python chars.
INJECT_MESSAGE_MAX_BYTES = 65_000

# Maximum items in the per-session queue before overflow rejection.
# Matches the existing slot queue contract.
INJECT_QUEUE_DEPTH_MAX = 50

# Maximum raw HTTP body size (bytes).  Enforced by reading at most this
# many bytes before JSON-parsing, so an unbounded POST cannot OOM the
# gateway even if Content-Length lies.
INJECT_BODY_MAX_BYTES = 128 * 1024

# Maximum length for source_tag and delivery_key.
_SOURCE_TAG_MAX_LEN = 128
_DELIVERY_KEY_MAX_LEN = 256

# Dedupe window: delivery keys older than this are evicted.
_DEDUPE_TTL_SECS = 3600  # 1 hour

# Maximum number of delivery keys tracked.
_DEDUPE_MAX_ENTRIES = 4096

# ── Dedupe store ──

# OrderedDict keyed by (session_key, delivery_key) -> {status, ts}
_dedupe_registry: collections.OrderedDict[tuple[str, str], dict[str, Any]] = (
    collections.OrderedDict()
)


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


def _dedupe_check(session_key: str, delivery_key: str) -> dict[str, Any] | None:
    """Return the prior result for *(session_key, delivery_key)*, or None."""
    _dedupe_prune()
    entry = _dedupe_registry.get((session_key, delivery_key))
    if entry is None:
        return None
    # Refresh position (LRU)
    _dedupe_registry.move_to_end((session_key, delivery_key))
    return entry


def _dedupe_record(
    session_key: str,
    delivery_key: str,
    status: str,
    *,
    outcome: str | None = None,
    result_text: str | None = None,
) -> None:
    """Record a (session_key, delivery_key) -> status mapping.

    When *outcome* and *result_text* are supplied the entry is considered
    **terminal**: the turn completed and the redacted result is known.  A
    redelivery that supplies fresh callbackUrl/token/context fields can
    replay the callback without re-running the turn.

    Only *outcome* (low cardinality) and a bounded *result_text* (never
    URL, token, or context) are stored — no callback secrets.
    """
    entry: dict[str, Any] = {
        "status": status,
        "_mono": time.monotonic(),
    }
    if outcome is not None:
        entry["outcome"] = outcome
    if result_text is not None:
        # Bound the stored text — same limit as the callback payload.
        from kiro_crew.dashboard.completion_callback import (
            CALLBACK_RESULT_MAX_BYTES,
            truncate_utf8,
        )

        entry["resultText"] = truncate_utf8(result_text, CALLBACK_RESULT_MAX_BYTES)
    _dedupe_registry[(session_key, delivery_key)] = entry
    _dedupe_prune()


def dedupe_record_terminal(
    session_key: str,
    delivery_key: str,
    outcome: str,
    result_text: str,
) -> None:
    """Record terminal completion for an already-registered delivery key.

    Called by the turn-completion callback closure after the turn finishes.
    Updates the existing dedupe entry in-place.  If the entry has already
    been evicted, re-creates it with status ``"completed_replay"``.
    """
    key = (session_key, delivery_key)
    entry = _dedupe_registry.get(key)
    if entry is not None:
        from kiro_crew.dashboard.completion_callback import (
            CALLBACK_RESULT_MAX_BYTES,
            truncate_utf8,
        )

        entry["outcome"] = outcome
        entry["resultText"] = truncate_utf8(result_text, CALLBACK_RESULT_MAX_BYTES)
        _dedupe_registry.move_to_end(key)
    else:
        # Entry evicted; re-create with terminal payload.
        _dedupe_record(
            session_key,
            delivery_key,
            "completed_replay",
            outcome=outcome,
            result_text=result_text,
        )


def reset_dedupe() -> None:
    """Clear the dedupe registry. Test-only."""
    _dedupe_registry.clear()


# ── SEL helper ──


def _sel():
    """Late-binding SEL for test monkeypatch compatibility."""
    import kiro_crew.dashboard.handlers as _pkg

    return _pkg.sel()


# ── Handler ──


def _build_turn_complete_callback(
    slot: Any,
    qid: str,
    callback_url: str,
    callback_token: str | None,
    callback_context: str | None,
    session_key: str,
) -> None:
    """Attach a ``_on_turn_complete`` closure to the queue entry *qid*.

    The closure captures the callback secrets in a process-local scope.
    It is plucked by ``_start_next_queued_turn`` when the entry drains
    and threaded into ``_run_chat``'s finally block.  Fires exactly once.
    """
    # Walk the queue to find the entry we just appended.
    target = None
    for item in slot._queue:
        if item.get("id") == qid:
            target = item
            break
    if target is None:
        return  # Should never happen; defensive.

    delivery_key = target.get("meta", {}).get("delivery_key")
    _fired: list[bool] = [False]

    async def _on_turn_complete(outcome: str, result_text: str) -> None:
        """Fire the completion callback exactly once, best-effort.

        Records the terminal completion in the dedupe registry BEFORE
        attempting transport.  If transport fails, a redelivery that
        supplies fresh callback fields can replay the result without
        re-running the turn.
        """
        if _fired[0]:
            return
        _fired[0] = True

        from kiro_crew.dashboard.completion_callback import post_completion_callback

        cb_text = result_text
        if cb_text:
            cb_text, _ = redact_exfiltration_urls(cb_text)
            cb_text, _ = redact_credentials(cb_text)

        # Record terminal completion BEFORE transport attempt.
        # On failure the bus entry remains pending; redelivery can
        # replay from the stored terminal without re-running the turn.
        if isinstance(delivery_key, str) and delivery_key:
            dedupe_record_terminal(session_key, delivery_key, outcome, cb_text)

        try:
            await asyncio.to_thread(
                post_completion_callback,
                callback_url,
                callback_token,
                callback_context,
                session_key,
                outcome,
                cb_text,
            )
        except Exception:
            logger.exception(
                "Inject completion callback failed: session=%s delivery_key=%s",
                session_key,
                delivery_key or "unknown",
            )

    target["_on_turn_complete"] = _on_turn_complete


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
        400: missing/invalid fields, message too long, body too large
        404: session_not_found (no slot with that key)
        429: queue_full (queue depth exceeds INJECT_QUEUE_DEPTH_MAX)
        500: unexpected internal error
    """
    state: DashboardState = request.app["state"]

    # ── Enforce body size limit via bounded read ──
    try:
        raw_body = await request.content.read(INJECT_BODY_MAX_BYTES + 1)
    except Exception:
        return web.json_response(
            {"error": "failed to read request body", "code": "body_read_error"},
            status=400,
        )
    if len(raw_body) > INJECT_BODY_MAX_BYTES:
        return web.json_response(
            {
                "error": f"request body exceeds {INJECT_BODY_MAX_BYTES} bytes",
                "code": "body_too_large",
            },
            status=400,
        )

    # ── Parse JSON from bounded bytes ──
    import json as _json

    try:
        body = _json.loads(raw_body)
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
    # Enforce as actual UTF-8 bytes.
    message_bytes = len(message.encode("utf-8"))
    if message_bytes > INJECT_MESSAGE_MAX_BYTES:
        return web.json_response(
            {
                "error": f"message exceeds {INJECT_MESSAGE_MAX_BYTES} bytes",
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
    if len(delivery_key) > _DELIVERY_KEY_MAX_LEN:
        return web.json_response(
            {
                "error": f"delivery_key exceeds {_DELIVERY_KEY_MAX_LEN} chars",
                "code": "delivery_key_too_long",
            },
            status=400,
        )

    raw_source_tag = body.get("source_tag", "internal")
    if not isinstance(raw_source_tag, str):
        raw_source_tag = "internal"
    source_tag = sanitize_string(raw_source_tag)[:_SOURCE_TAG_MAX_LEN]

    # ── Optional completion-callback fields ──
    callback_url = body.get("callbackUrl")
    callback_token = body.get("callbackToken")
    callback_context = body.get("callbackContext")
    if callback_url is not None and not isinstance(callback_url, str):
        return web.json_response(
            {"error": "callbackUrl must be a string", "code": "callback_url_not_a_string"},
            status=400,
        )
    if callback_token is not None and not isinstance(callback_token, str):
        return web.json_response(
            {"error": "callbackToken must be a string", "code": "callback_token_not_a_string"},
            status=400,
        )
    if callback_context is not None and not isinstance(callback_context, str):
        return web.json_response(
            {"error": "callbackContext must be a string", "code": "callback_context_not_a_string"},
            status=400,
        )
    if callback_url:
        from kiro_crew.dashboard.completion_callback import validate_callback_url

        _cb_err = validate_callback_url(callback_url)
        if _cb_err is not None:
            _code = "callback_url_not_loopback" if "loopback" in _cb_err else "callback_url_invalid"
            return web.json_response(
                {"error": _cb_err, "code": _code},
                status=400,
            )

    # ── Dedupe check (scoped by session_key) ──
    prior = _dedupe_check(session_key, delivery_key)
    if prior is not None:
        prior_outcome = prior.get("outcome")
        prior_result = prior.get("resultText")
        has_terminal = prior_outcome is not None and prior_result is not None

        # Redelivery with new callback fields after terminal completion:
        # replay the stored result without re-running the turn.  The bus
        # daemon retries after transport failure; the original callback
        # closure is gone (process-local, fired once) but the terminal
        # completion was recorded in the dedupe entry before transport.
        if has_terminal and callback_url:
            from kiro_crew.dashboard.completion_callback import validate_callback_url

            _replay_err = validate_callback_url(callback_url)
            if _replay_err is None:
                _sel().log_api_access(
                    caller="internal",
                    operation="session_inject",
                    outcome="duplicate_replay",
                    source="internal",
                    resources=f"session={session_key};delivery_key={delivery_key}",
                )

                async def _replay_callback() -> None:
                    from kiro_crew.dashboard.completion_callback import (
                        post_completion_callback,
                    )

                    try:
                        await asyncio.to_thread(
                            post_completion_callback,
                            callback_url,
                            callback_token,
                            callback_context,
                            session_key,
                            str(prior_outcome),
                            prior_result or "",
                        )
                    except Exception:
                        logger.debug(
                            "Replay callback failed: session=%s delivery_key=%s",
                            session_key,
                            delivery_key,
                            exc_info=True,
                        )

                _replay_task = asyncio.ensure_future(_replay_callback())
                state._background_tasks.add(_replay_task)

                def _replay_done(t: "asyncio.Task") -> None:  # type: ignore[type-arg]
                    state._background_tasks.discard(t)
                    if not t.cancelled():
                        exc = t.exception()
                        if exc is not None:
                            logger.debug("Replay callback task error: %s", exc)

                _replay_task.add_done_callback(_replay_done)

                return web.json_response(
                    {
                        "status": "duplicate",
                        "session_key": session_key,
                        "delivery_key": delivery_key,
                        "original_status": prior["status"],
                        "replay": True,
                    },
                    status=200,
                )

        # Non-terminal duplicate (still running/queued) or no new callback:
        # return the original status without registering a second callback.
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
            status=200,
        )

    # ── Find the target slot ──
    slot = state.get_slot(session_key)
    if slot is None:
        # Do NOT record in dedupe — a later retry may find the session.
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
                "code": "session_not_found",
                "session_key": session_key,
                "delivery_key": delivery_key,
            },
            status=404,
        )

    # ── Queue overflow check ──
    if slot.queue_depth >= INJECT_QUEUE_DEPTH_MAX:
        # Do NOT record in dedupe — a later retry may succeed.
        _sel().log_api_access(
            caller="internal",
            operation="session_inject",
            outcome="queue_full",
            source="internal",
            resources=(
                f"session={session_key};delivery_key={delivery_key};" f"depth={slot.queue_depth}"
            ),
        )
        return web.json_response(
            {
                "status": "queue_full",
                "code": "queue_full",
                "session_key": session_key,
                "delivery_key": delivery_key,
                "queue_depth": slot.queue_depth,
            },
            status=429,
        )

    # ── Redact for safety ──
    safe_message, _ = redact_exfiltration_urls(message)
    safe_message, _ = redact_credentials(safe_message)

    # ── Prefix with external-source header so the model knows provenance ──
    model_message = f"[External injection via {source_tag}]\n{safe_message}"

    from kiro_crew.dashboard.session_control import containment_meta

    inject_meta = {
        **containment_meta(state, slot),
        "source_tag": source_tag,
        "delivery_key": delivery_key,
        "injected": True,
        "injected_at": datetime.now(timezone.utc).isoformat(),
        "injectKind": "external",
    }

    # ── Enqueue via the canonical queue path for BOTH idle and busy ──
    qid = slot.queue_append(
        model_message,
        kind=EXTERNAL_INJECT_KIND,
        meta=inject_meta,
    )

    # ── Attach turn-completion callback closure (process-local) ──
    # The closure is a private field on the queue entry dict, plucked by
    # _start_next_queued_turn when this entry drains. It fires exactly once
    # after _run_chat completes/times out/errors, carrying the outcome and
    # the assistant result text produced by THAT turn only.
    #
    # Process-local by design: gateway restart loses the closure, the bus
    # entry remains unacked and redelivers. No callback secrets (URL, token)
    # are persisted to transcript, session snapshot, log, or WS frame.
    if callback_url:
        _build_turn_complete_callback(
            slot, qid, callback_url, callback_token, callback_context, session_key
        )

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

    if not slot.running:
        # Session is idle — drain the queue immediately via the canonical path.
        try:
            from kiro_crew.dashboard.chat_runner import _start_next_queued_turn

            started = await _start_next_queued_turn(state, slot)
            if started:
                status = "started"
            else:
                # Should not happen — we just enqueued. Treat as queued.
                status = "queued"
        except Exception:
            logger.exception(
                "Session inject failed to drain queue: session=%s delivery_key=%s",
                session_key,
                delivery_key,
            )
            # The message IS in the queue — it will be drained on the next
            # turn completion. Do NOT remove it. Record as queued so a retry
            # deduplicates correctly.
            status = "queued"
    else:
        status = "queued"

    _dedupe_record(session_key, delivery_key, status)

    _sel().log_api_access(
        caller="internal",
        operation="session_inject",
        outcome=status,
        source="internal",
        resources=f"session={session_key};delivery_key={delivery_key};queue_id={qid}",
    )
    logger.info(
        "Session inject %s: session=%s delivery_key=%s source=%s depth=%d",
        status,
        session_key,
        delivery_key,
        source_tag,
        slot.queue_depth,
    )
    return web.json_response(
        {
            "status": status,
            "session_key": session_key,
            "delivery_key": delivery_key,
            "queue_depth": slot.queue_depth,
        },
    )
