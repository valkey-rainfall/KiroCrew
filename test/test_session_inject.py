"""Tests for ``POST /api/internal/session-inject`` — queued session injection.

Covers: idle turn start, busy FIFO queuing, no-cancellation guarantee,
dedupe/retry, missing/deleted session, queue overflow, and field validation.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from kiro_crew.dashboard.session_inject import (
    INJECT_MESSAGE_MAX_LEN,
    INJECT_QUEUE_DEPTH_MAX,
    api_session_inject,
    reset_dedupe,
)

# ── Helpers ──


def _make_state_with_slot(slot_key: str = "chat-1", *, running: bool = False):
    """Minimal DashboardState stub with one slot."""
    state = MagicMock()
    state._background_tasks = set()
    state.broadcast_ws = MagicMock()
    state.push_slots_update = MagicMock()
    state.run_background_turn = MagicMock(side_effect=lambda slot, coro: coro)

    slot = MagicMock()
    slot.key = slot_key
    slot.running = running
    slot.queue_depth = 0
    slot._queue = []
    slot.messages = []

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


def _request(state, body: dict):
    """Build a mock aiohttp request with the given body and state."""
    request = MagicMock()
    request.app = {"state": state}

    async def _json():
        return body

    request.json = _json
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


# ── Idle session: turn started ──


class TestIdleSessionStartsTurn:
    def test_idle_session_starts_turn(self, monkeypatch):
        state, slot = _make_state_with_slot(running=False)
        mock_spawn = MagicMock(return_value=MagicMock())
        mock_run_chat = MagicMock(return_value=AsyncMock()())
        monkeypatch.setattr(
            "kiro_crew.dashboard.turn_dispatch.spawn_guarded_turn",
            mock_spawn,
        )
        monkeypatch.setattr(
            "kiro_crew.dashboard.chat_runner._run_chat",
            mock_run_chat,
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
        # The user row was appended to the slot
        slot.append.assert_called_once()
        # spawn_guarded_turn was called
        mock_spawn.assert_called_once()

    def test_idle_session_message_is_appended_with_injection_meta(self, monkeypatch):
        state, slot = _make_state_with_slot(running=False)
        mock_spawn = MagicMock(return_value=MagicMock())
        mock_run_chat = MagicMock(return_value=AsyncMock()())
        monkeypatch.setattr(
            "kiro_crew.dashboard.turn_dispatch.spawn_guarded_turn",
            mock_spawn,
        )
        monkeypatch.setattr(
            "kiro_crew.dashboard.chat_runner._run_chat",
            mock_run_chat,
        )

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "injected msg",
                "delivery_key": "dk-2",
                "source_tag": "bus:rimuru",
            },
        )
        asyncio.run(api_session_inject(req))

        call_args = slot.append.call_args
        assert call_args[0][0] == "user"
        assert call_args[0][1] == "injected msg"
        meta = (
            call_args[1].get("meta") or call_args[0][3]
            if len(call_args[0]) > 3
            else call_args[1].get("meta")
        )
        assert meta["injected"] is True
        assert meta["source_tag"] == "bus:rimuru"
        assert meta["delivery_key"] == "dk-2"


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
        # Verify kind=session_inject
        call_args = slot.queue_append.call_args
        assert call_args[1].get("kind") or call_args[0][1] == "session_inject"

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


# ── Dedupe / retry ──


class TestDeduplication:
    def test_duplicate_delivery_key_returns_409(self):
        state, slot = _make_state_with_slot(running=True)

        body = {
            "session_key": "chat-1",
            "message": "first delivery",
            "delivery_key": "dk-dup",
        }
        # First delivery
        resp1 = asyncio.run(api_session_inject(_request(state, body)))
        assert _body(resp1)["status"] == "queued"

        # Retry with same delivery_key
        resp2 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp2.status == 409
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

    def test_session_not_found_is_recorded_for_dedupe(self):
        state = MagicMock()
        state.get_slot = MagicMock(return_value=None)

        body = {
            "session_key": "nonexistent",
            "message": "hello",
            "delivery_key": "dk-nf",
        }
        resp1 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp1.status == 404
        assert _body(resp1)["status"] == "session_not_found"

        # Retry should still be dedupe'd
        resp2 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp2.status == 409
        assert _body(resp2)["original_status"] == "session_not_found"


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

    def test_message_too_long(self):
        state = MagicMock()
        req = _request(
            state,
            {
                "session_key": "s",
                "message": "x" * (INJECT_MESSAGE_MAX_LEN + 1),
                "delivery_key": "dk",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "message_too_long"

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
        request = MagicMock()
        request.app = {"state": state}

        async def _bad_json():
            raise ValueError("bad json")

        request.json = _bad_json
        resp = asyncio.run(api_session_inject(request))
        assert resp.status == 400
        assert _body(resp)["code"] == "invalid_json"

    def test_non_dict_body(self):
        state = MagicMock()
        request = MagicMock()
        request.app = {"state": state}

        async def _json():
            return [1, 2, 3]

        request.json = _json
        resp = asyncio.run(api_session_inject(request))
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

        call_args = slot.queue_append.call_args
        meta = call_args[1].get("meta") or {}
        assert meta.get("source_tag") == "internal"


# ── Route is registered as strict internal ──


class TestRouteStrictInternal:
    def test_path_is_in_strict_internal(self):
        from kiro_crew.dashboard.server import _STRICT_INTERNAL_API_PATHS

        assert "/api/internal/session-inject" in _STRICT_INTERNAL_API_PATHS
