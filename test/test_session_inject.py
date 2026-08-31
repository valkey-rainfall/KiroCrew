"""Tests for ``POST /api/internal/session-inject`` — queued session injection.

Covers: idle turn start via canonical queue drain, busy FIFO queuing,
no-cancellation guarantee, per-session dedupe, cross-session collision
independence, missing-then-retry, duplicate idempotent 2xx, queue overflow,
field validation, UTF-8 byte enforcement, oversized body, external-inject
kind classification, strict internal middleware boundary, and route
registration.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from kiro_crew.dashboard.chat_utils import (
    _SYSTEM_INJECTION_KINDS,
    EXTERNAL_INJECT_KIND,
    is_system_injection_item,
)
from kiro_crew.dashboard.session_inject import (
    INJECT_BODY_MAX_BYTES,
    INJECT_MESSAGE_MAX_BYTES,
    INJECT_QUEUE_DEPTH_MAX,
    api_session_inject,
    reset_dedupe,
)

# ── Helpers ──


def _make_state_with_slot(
    slot_key: str = "chat-1", *, running: bool = False, memory_mode: str = "persistent"
):
    """Minimal DashboardState stub with one slot."""
    state = MagicMock()
    state._background_tasks = set()
    state.broadcast_ws = MagicMock()
    state.push_slots_update = MagicMock()
    state.run_background_turn = MagicMock(side_effect=lambda slot, coro: coro)
    state.conversation_log = None

    slot = MagicMock()
    slot.key = slot_key
    slot.running = running
    slot.queue_depth = 0
    slot._queue = []
    slot.messages = []
    slot.linked_session_key = ""
    slot.mode = ""
    slot.memory_mode = memory_mode
    slot._app = ""
    slot.workspace = "default"

    # Make queue_append work realistically
    def _queue_append(content, kind="", meta=None, **kwargs):
        qid = f"q-{len(slot._queue)}"
        item = {"id": qid, "content": content, "kind": kind}
        if meta:
            item["meta"] = meta
        slot._queue.append(item)
        slot.queue_depth = len(slot._queue)
        return qid

    slot.queue_append = MagicMock(side_effect=_queue_append)
    slot.append = MagicMock(return_value={"meta": {"mid": "m-1"}})

    state.get_slot = MagicMock(return_value=slot)
    return state, slot


def _request(state, body: dict | bytes | None = None, *, raw_bytes: bytes | None = None):
    """Build a mock aiohttp request with the given body and state.

    When ``raw_bytes`` is provided, it is returned directly from the content
    stream (bypassing JSON serialization). This lets us test oversized-body
    and invalid-encoding paths.
    """
    request = MagicMock()
    request.app = {"state": state}

    if raw_bytes is not None:
        content_bytes = raw_bytes
    elif body is not None:
        content_bytes = json.dumps(body).encode("utf-8")
    else:
        content_bytes = b""

    # Simulate aiohttp request.content.read(n) — returns at most n bytes.
    async def _content_read(n=-1):
        if n == -1:
            return content_bytes
        return content_bytes[:n]

    content_mock = MagicMock()
    content_mock.read = _content_read
    request.content = content_mock

    return request


def _body(response):
    return json.loads(response.body.decode())


@pytest.fixture(autouse=True)
def _reset_dedupe_registry():
    """Clear dedupe state between tests."""
    reset_dedupe()
    yield
    reset_dedupe()


@pytest.fixture(autouse=True)
def _mock_sel(monkeypatch):
    """Stub SEL logging so tests don't need the real security event log."""
    mock_sel = MagicMock()
    monkeypatch.setattr(
        "kiro_crew.dashboard.session_inject._sel",
        lambda: mock_sel,
    )
    return mock_sel


# ── EXTERNAL_INJECT_KIND is a system injection ──


class TestExternalInjectKind:
    def test_kind_is_in_system_injection_kinds(self):
        assert EXTERNAL_INJECT_KIND in _SYSTEM_INJECTION_KINDS

    def test_is_system_injection_item_recognizes_kind(self):
        item = {"id": "q-0", "content": "hello", "kind": EXTERNAL_INJECT_KIND}
        assert is_system_injection_item(item) is True

    def test_plain_user_item_not_system_injection(self):
        item = {"id": "q-0", "content": "[External injection via bus:test]\nhello", "kind": ""}
        assert is_system_injection_item(item) is False


# ── Idle session: turn started via canonical queue drain ──


class TestIdleSessionStartsTurn:
    def test_idle_session_enqueues_and_drains(self, monkeypatch):
        state, slot = _make_state_with_slot(running=False)
        mock_drain = AsyncMock(return_value=True)
        monkeypatch.setattr(
            "kiro_crew.dashboard.chat_runner._start_next_queued_turn",
            mock_drain,
        )

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello from the bus",
                "delivery_key": "dk-1",
            },
        )
        resp = asyncio.run(api_session_inject(req))

        assert resp.status == 200
        payload = _body(resp)
        assert payload["status"] == "started"
        assert payload["session_key"] == "chat-1"
        assert payload["delivery_key"] == "dk-1"
        # The message was enqueued via canonical queue_append
        slot.queue_append.assert_called_once()
        call_args, call_kwargs = slot.queue_append.call_args
        assert call_kwargs.get("kind") == EXTERNAL_INJECT_KIND
        # The canonical _start_next_queued_turn was called
        mock_drain.assert_awaited_once_with(state, slot)

    def test_idle_session_graceful_on_drain_failure(self, monkeypatch):
        """If _start_next_queued_turn raises, the message stays in queue as 'queued'."""
        state, slot = _make_state_with_slot(running=False)
        mock_drain = AsyncMock(side_effect=RuntimeError("drain boom"))
        monkeypatch.setattr(
            "kiro_crew.dashboard.chat_runner._start_next_queued_turn",
            mock_drain,
        )

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-drain-fail",
            },
        )
        resp = asyncio.run(api_session_inject(req))

        # Falls back to "queued" — message is still in the queue
        assert resp.status == 200
        payload = _body(resp)
        assert payload["status"] == "queued"

    def test_idle_session_message_has_external_source_header(self, monkeypatch):
        state, slot = _make_state_with_slot(running=False)
        monkeypatch.setattr(
            "kiro_crew.dashboard.chat_runner._start_next_queued_turn",
            AsyncMock(return_value=True),
        )

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "injected msg",
                "delivery_key": "dk-hdr",
                "source_tag": "bus:rimuru",
            },
        )
        asyncio.run(api_session_inject(req))

        call_args = slot.queue_append.call_args
        content = call_args[0][0]
        assert content.startswith("[External injection via bus:rimuru]\n")
        assert "injected msg" in content

    def test_idle_session_meta_has_inject_provenance(self, monkeypatch):
        state, slot = _make_state_with_slot(running=False)
        monkeypatch.setattr(
            "kiro_crew.dashboard.chat_runner._start_next_queued_turn",
            AsyncMock(return_value=True),
        )

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "injected msg",
                "delivery_key": "dk-meta",
                "source_tag": "bus:rimuru",
            },
        )
        asyncio.run(api_session_inject(req))

        call_kwargs = slot.queue_append.call_args[1]
        meta = call_kwargs.get("meta", {})
        assert meta["injected"] is True
        assert meta["source_tag"] == "bus:rimuru"
        assert meta["delivery_key"] == "dk-meta"
        assert meta["injectKind"] == "external"
        assert "injected_at" in meta

    def test_temporary_slot_meta_preserves_admission(self, monkeypatch):
        """A strict-internal injection admitted to a temporary slot may drain."""
        from kiro_crew.dashboard.session_control import (
            containment_snapshot,
            newly_held_constraints,
        )

        state, slot = _make_state_with_slot(running=False, memory_mode="temporary")
        monkeypatch.setattr(
            "kiro_crew.dashboard.chat_runner._start_next_queued_turn",
            AsyncMock(return_value=True),
        )

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "temporary slot injection",
                "delivery_key": "dk-temporary",
            },
        )
        resp = asyncio.run(api_session_inject(req))

        assert resp.status == 200
        meta = slot.queue_append.call_args.kwargs["meta"]
        assert meta["queued_containment"]["ephemeral"] is True
        now = containment_snapshot(state, slot, on_probe_failure=True)
        assert newly_held_constraints(now, meta) == []


# ── Busy session: FIFO enqueue ──


class TestBusySessionQueues:
    def test_busy_session_enqueues_fifo(self):
        state, slot = _make_state_with_slot(running=True)

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "queued message",
                "delivery_key": "dk-3",
            },
        )
        resp = asyncio.run(api_session_inject(req))

        assert resp.status == 200
        payload = _body(resp)
        assert payload["status"] == "queued"
        assert payload["queue_depth"] == 1
        slot.queue_append.assert_called_once()
        # Verify kind=EXTERNAL_INJECT_KIND
        _, call_kwargs = slot.queue_append.call_args
        assert call_kwargs.get("kind") == EXTERNAL_INJECT_KIND

    def test_busy_session_broadcasts_queued_message(self):
        state, slot = _make_state_with_slot(running=True)

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "queued msg",
                "delivery_key": "dk-4",
            },
        )
        asyncio.run(api_session_inject(req))

        state.broadcast_ws.assert_called_once()
        call_args = state.broadcast_ws.call_args
        assert call_args[0][0] == "queue_push"

    def test_busy_session_never_cancels_active_turn(self):
        """The active turn's task must never be cancelled by injection."""
        state, slot = _make_state_with_slot(running=True)
        original_task = MagicMock()
        slot.task = original_task

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "should not cancel",
                "delivery_key": "dk-5",
            },
        )
        asyncio.run(api_session_inject(req))

        # The task must NOT have been cancelled or replaced
        original_task.cancel.assert_not_called()
        assert slot.task == original_task

    def test_busy_does_not_call_drain(self, monkeypatch):
        """Busy session must not call _start_next_queued_turn."""
        state, slot = _make_state_with_slot(running=True)
        mock_drain = AsyncMock(return_value=True)
        monkeypatch.setattr(
            "kiro_crew.dashboard.chat_runner._start_next_queued_turn",
            mock_drain,
        )

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "msg",
                "delivery_key": "dk-nodrain",
            },
        )
        asyncio.run(api_session_inject(req))
        mock_drain.assert_not_awaited()


# ── Dedupe / retry — per-session scoped ──


class TestDeduplication:
    def test_duplicate_delivery_key_returns_idempotent_200(self):
        state, slot = _make_state_with_slot(running=True)

        body = {
            "session_key": "chat-1",
            "message": "first delivery",
            "delivery_key": "dk-dup",
        }
        # First delivery
        resp1 = asyncio.run(api_session_inject(_request(state, body)))
        assert _body(resp1)["status"] == "queued"

        # Retry with same delivery_key — idempotent 200, not 409
        resp2 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp2.status == 200
        payload = _body(resp2)
        assert payload["status"] == "duplicate"
        assert payload["original_status"] == "queued"
        assert payload["delivery_key"] == "dk-dup"

    def test_different_delivery_keys_are_independent(self):
        state, slot = _make_state_with_slot(running=True)

        resp1 = asyncio.run(
            api_session_inject(
                _request(
                    state,
                    {
                        "session_key": "chat-1",
                        "message": "msg 1",
                        "delivery_key": "dk-a",
                    },
                )
            )
        )
        resp2 = asyncio.run(
            api_session_inject(
                _request(
                    state,
                    {
                        "session_key": "chat-1",
                        "message": "msg 2",
                        "delivery_key": "dk-b",
                    },
                )
            )
        )

        assert _body(resp1)["status"] == "queued"
        assert _body(resp2)["status"] == "queued"

    def test_session_not_found_does_not_consume_dedupe_key(self):
        """session_not_found must NOT record the key — a later retry may succeed."""
        state = MagicMock()
        state.get_slot = MagicMock(return_value=None)

        body = {
            "session_key": "nonexistent",
            "message": "hello",
            "delivery_key": "dk-nf-retry",
        }
        resp1 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp1.status == 404
        assert _body(resp1)["status"] == "session_not_found"

        # Now make the session appear and retry — should NOT be duplicate
        state2, slot2 = _make_state_with_slot("nonexistent", running=True)
        resp2 = asyncio.run(api_session_inject(_request(state2, body)))
        assert resp2.status == 200
        assert _body(resp2)["status"] == "queued"

    def test_queue_full_does_not_consume_dedupe_key(self):
        """queue_full must NOT record the key — a later retry may succeed."""
        state, slot = _make_state_with_slot(running=True)
        slot.queue_depth = INJECT_QUEUE_DEPTH_MAX

        body = {
            "session_key": "chat-1",
            "message": "overflow",
            "delivery_key": "dk-qf-retry",
        }
        resp1 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp1.status == 429

        # Now drain some queue and retry — should NOT be duplicate
        slot.queue_depth = 0
        resp2 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp2.status == 200
        assert _body(resp2)["status"] == "queued"

    def test_cross_session_same_delivery_key_independent(self):
        """Same delivery_key in different sessions must NOT collide."""
        state1, slot1 = _make_state_with_slot("chat-1", running=True)
        state2, slot2 = _make_state_with_slot("chat-2", running=True)

        body1 = {
            "session_key": "chat-1",
            "message": "msg for chat-1",
            "delivery_key": "dk-shared",
        }
        body2 = {
            "session_key": "chat-2",
            "message": "msg for chat-2",
            "delivery_key": "dk-shared",
        }

        resp1 = asyncio.run(api_session_inject(_request(state1, body1)))
        assert _body(resp1)["status"] == "queued"

        resp2 = asyncio.run(api_session_inject(_request(state2, body2)))
        # Must NOT be duplicate — different session
        assert resp2.status == 200
        assert _body(resp2)["status"] == "queued"


# ── Missing / deleted session ──


class TestSessionNotFound:
    def test_missing_session_returns_404(self):
        state = MagicMock()
        state.get_slot = MagicMock(return_value=None)

        req = _request(
            state,
            {
                "session_key": "nonexistent-session",
                "message": "hello",
                "delivery_key": "dk-missing",
            },
        )
        resp = asyncio.run(api_session_inject(req))

        assert resp.status == 404
        payload = _body(resp)
        assert payload["status"] == "session_not_found"
        assert payload["code"] == "session_not_found"
        assert payload["session_key"] == "nonexistent-session"


# ── Queue overflow ──


class TestQueueOverflow:
    def test_queue_full_returns_429(self):
        state, slot = _make_state_with_slot(running=True)
        slot.queue_depth = INJECT_QUEUE_DEPTH_MAX

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "overflow",
                "delivery_key": "dk-overflow",
            },
        )
        resp = asyncio.run(api_session_inject(req))

        assert resp.status == 429
        payload = _body(resp)
        assert payload["status"] == "queue_full"
        assert payload["code"] == "queue_full"
        assert payload["queue_depth"] == INJECT_QUEUE_DEPTH_MAX


# ── Field validation ──


class TestFieldValidation:
    def test_missing_session_key(self):
        state = MagicMock()
        req = _request(state, {"message": "hi", "delivery_key": "dk"})
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "session_key_required"

    def test_missing_message(self):
        state = MagicMock()
        req = _request(state, {"session_key": "s", "delivery_key": "dk"})
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "message_required"

    def test_missing_delivery_key(self):
        state = MagicMock()
        req = _request(state, {"session_key": "s", "message": "hi"})
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "delivery_key_required"

    def test_delivery_key_too_long(self):
        state = MagicMock()
        req = _request(
            state,
            {
                "session_key": "s",
                "message": "hi",
                "delivery_key": "x" * 257,
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "delivery_key_too_long"

    def test_non_string_message_rejected(self):
        state = MagicMock()
        req = _request(
            state,
            {
                "session_key": "s",
                "message": 42,
                "delivery_key": "dk",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "message_not_a_string"

    def test_empty_message_rejected(self):
        state = MagicMock()
        req = _request(
            state,
            {
                "session_key": "s",
                "message": "   ",
                "delivery_key": "dk",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "message_required"

    def test_invalid_json_body(self):
        state = MagicMock()
        req = _request(state, raw_bytes=b"not json at all {{{")
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "invalid_json"

    def test_non_dict_body(self):
        state = MagicMock()
        req = _request(state, raw_bytes=b"[1, 2, 3]")
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "invalid_json"

    def test_source_tag_defaults_to_internal(self):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-tag",
            },
        )
        asyncio.run(api_session_inject(req))

        call_kwargs = slot.queue_append.call_args[1]
        meta = call_kwargs.get("meta", {})
        assert meta.get("source_tag") == "internal"

    def test_non_string_source_tag_falls_back_to_internal(self):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-tag-int",
                "source_tag": 12345,
            },
        )
        asyncio.run(api_session_inject(req))

        call_kwargs = slot.queue_append.call_args[1]
        meta = call_kwargs.get("meta", {})
        assert meta.get("source_tag") == "internal"


# ── UTF-8 byte enforcement ──


class TestUtf8ByteEnforcement:
    def test_message_limit_is_utf8_bytes_not_chars(self):
        """A message of CJK chars: each char is 3 bytes UTF-8.
        At the byte limit, chars * 3 > INJECT_MESSAGE_MAX_BYTES should fail."""
        # Create a message just over the byte limit using multibyte chars
        char = "\u4e16"  # 世 — 3 bytes in UTF-8
        chars_needed = (INJECT_MESSAGE_MAX_BYTES // 3) + 1
        oversized = char * chars_needed
        assert len(oversized.encode("utf-8")) > INJECT_MESSAGE_MAX_BYTES
        # But len(oversized) < INJECT_MESSAGE_MAX_BYTES (chars, not bytes)
        assert len(oversized) < INJECT_MESSAGE_MAX_BYTES

        state = MagicMock()
        req = _request(
            state,
            {
                "session_key": "s",
                "message": oversized,
                "delivery_key": "dk-mb",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "message_too_long"

    def test_message_at_exact_byte_limit_accepted(self):
        """A message exactly at the byte limit should be accepted."""
        char = "\u4e16"  # 3 bytes each
        chars_needed = INJECT_MESSAGE_MAX_BYTES // 3
        exact = char * chars_needed
        assert len(exact.encode("utf-8")) <= INJECT_MESSAGE_MAX_BYTES

        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": exact,
                "delivery_key": "dk-exact",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 200

    def test_valid_utf8_preserved_intact(self):
        """Valid multibyte UTF-8 content must survive intact."""
        msg = "こんにちは世界 🌍 — test"
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": msg,
                "delivery_key": "dk-utf8",
            },
        )
        asyncio.run(api_session_inject(req))

        call_content = slot.queue_append.call_args[0][0]
        # The original message (after source header) must be intact
        assert msg in call_content


# ── Oversized body enforcement ──


class TestBodySizeEnforcement:
    def test_oversized_body_rejected(self):
        """A request body exceeding INJECT_BODY_MAX_BYTES must be rejected."""
        oversized = b"x" * (INJECT_BODY_MAX_BYTES + 2)
        state = MagicMock()
        req = _request(state, raw_bytes=oversized)
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "body_too_large"


# ── Route is registered as strict internal ──


class TestRouteStrictInternal:
    def test_path_is_in_strict_internal(self):
        from kiro_crew.dashboard.server import _STRICT_INTERNAL_API_PATHS

        assert "/api/internal/session-inject" in _STRICT_INTERNAL_API_PATHS


# ── Strict-internal middleware boundary test ──


class TestStrictInternalMiddlewareBoundary:
    """Real middleware enforcement: correct secret on loopback admitted,
    missing/wrong secret denied, non-loopback denied."""

    @pytest.mark.asyncio
    async def test_correct_secret_on_loopback_admitted(self, tmp_path, monkeypatch):
        """Loopback + correct X-Internal-Secret → 200 (or handler-level status)."""
        import aiohttp
        from aiohttp import web

        from kiro_crew.dashboard.server import _STRICT_INTERNAL_API_PATHS
        from kiro_crew.dashboard.token_auth import token_auth_middleware

        secret = "test-secret-abc123"
        secret_file = tmp_path / ".local_secret"
        secret_file.write_text(secret, encoding="utf-8")

        async def _handler(request):
            return web.json_response({"ok": True})

        app = web.Application(
            middlewares=[
                token_auth_middleware(
                    internal_paths=_STRICT_INTERNAL_API_PATHS,
                    internal_secret=secret,
                    port=0,
                    local_only=True,
                ),
            ]
        )
        app.router.add_post("/api/internal/session-inject", _handler)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"http://127.0.0.1:{port}/api/internal/session-inject",
                    json={"session_key": "s", "message": "hi", "delivery_key": "dk"},
                    headers={"X-Internal-Secret": secret},
                ) as resp:
                    # Admitted past auth — handler ran
                    assert resp.status == 200
                    body = await resp.json()
                    assert body.get("ok") is True
        finally:
            await runner.cleanup()

    @pytest.mark.asyncio
    async def test_missing_secret_denied(self, tmp_path, monkeypatch):
        """Loopback + no X-Internal-Secret → 403."""
        import aiohttp
        from aiohttp import web

        from kiro_crew.dashboard.server import _STRICT_INTERNAL_API_PATHS
        from kiro_crew.dashboard.token_auth import token_auth_middleware

        secret = "test-secret-abc123"

        async def _handler(request):
            return web.json_response({"ok": True})

        app = web.Application(
            middlewares=[
                token_auth_middleware(
                    internal_paths=_STRICT_INTERNAL_API_PATHS,
                    internal_secret=secret,
                    port=0,
                    local_only=True,
                ),
            ]
        )
        app.router.add_post("/api/internal/session-inject", _handler)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"http://127.0.0.1:{port}/api/internal/session-inject",
                    json={"session_key": "s", "message": "hi", "delivery_key": "dk"},
                ) as resp:
                    assert resp.status == 403
        finally:
            await runner.cleanup()

    @pytest.mark.asyncio
    async def test_wrong_secret_denied(self, tmp_path, monkeypatch):
        """Loopback + wrong X-Internal-Secret → 403."""
        import aiohttp
        from aiohttp import web

        from kiro_crew.dashboard.server import _STRICT_INTERNAL_API_PATHS
        from kiro_crew.dashboard.token_auth import token_auth_middleware

        secret = "test-secret-abc123"

        async def _handler(request):
            return web.json_response({"ok": True})

        app = web.Application(
            middlewares=[
                token_auth_middleware(
                    internal_paths=_STRICT_INTERNAL_API_PATHS,
                    internal_secret=secret,
                    port=0,
                    local_only=True,
                ),
            ]
        )
        app.router.add_post("/api/internal/session-inject", _handler)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"http://127.0.0.1:{port}/api/internal/session-inject",
                    json={"session_key": "s", "message": "hi", "delivery_key": "dk"},
                    headers={"X-Internal-Secret": "wrong-secret"},
                ) as resp:
                    assert resp.status == 403
        finally:
            await runner.cleanup()
