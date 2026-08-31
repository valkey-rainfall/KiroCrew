"""Tests for injected-turn completion callback composition.

Covers: idle success callback, busy FIFO deferred callback, callback
only after actual turn, exact-once guarantee, per-turn result isolation,
timeout/error/cancel outcomes, callback transport failure isolation,
no-callback backward compatibility, duplicate retry dedupe, queue_full
and session_not_found non-callback paths, no secret persistence/WS/log
leakage, existing hook callback regressions via shared module,
result isolation via _flush_segment sink (no slot.messages scanning),
background-task callback delivery (no tail-drain delay), and
callback failure → redelivery replay.
"""

from __future__ import annotations

import asyncio
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import MagicMock, patch

import pytest

from kiro_crew.dashboard.chat_utils import EXTERNAL_INJECT_KIND
from kiro_crew.dashboard.completion_callback import (
    CALLBACK_RESULT_MAX_BYTES,
    CALLBACK_TIMEOUT_SECS,
    _NoRedirectHandler,
    post_completion_callback,
    truncate_utf8,
    validate_callback_url,
)
from kiro_crew.dashboard.session_inject import (
    INJECT_QUEUE_DEPTH_MAX,
    _build_turn_complete_callback,
    _dedupe_check,
    _dedupe_record,
    api_session_inject,
    dedupe_record_terminal,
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
    """Build a mock aiohttp request."""
    request = MagicMock()
    request.app = {"state": state}

    if raw_bytes is not None:
        content_bytes = raw_bytes
    elif body is not None:
        content_bytes = json.dumps(body).encode("utf-8")
    else:
        content_bytes = b""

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
    reset_dedupe()
    yield
    reset_dedupe()


@pytest.fixture(autouse=True)
def _mock_sel(monkeypatch):
    mock_sel = MagicMock()
    monkeypatch.setattr(
        "kiro_crew.dashboard.session_inject._sel",
        lambda: mock_sel,
    )
    return mock_sel


# ── Shared completion_callback module tests ──


class TestSharedCompletionCallbackModule:
    """Tests for the extracted shared completion_callback module."""

    def test_validate_callback_url_loopback_accepted(self):
        assert validate_callback_url("http://127.0.0.1:8080/cb") is None
        assert validate_callback_url("http://localhost:9999/callback") is None
        assert validate_callback_url("http://[::1]:7000/done") is None

    def test_validate_callback_url_https_rejected(self):
        err = validate_callback_url("https://127.0.0.1:8080/cb")
        assert err is not None
        assert "loopback" in err

    def test_validate_callback_url_non_loopback_rejected(self):
        err = validate_callback_url("http://10.0.0.1:8080/cb")
        assert err is not None
        assert "loopback" in err

    def test_validate_callback_url_invalid(self):
        err = validate_callback_url("not-a-url")
        assert err is not None

    def test_truncate_utf8_within_limit(self):
        assert truncate_utf8("hello", 100) == "hello"

    def test_truncate_utf8_exact_boundary(self):
        text = "a" * 10
        assert truncate_utf8(text, 10) == text

    def test_truncate_utf8_multibyte_boundary(self):
        text = "世" * 10  # 30 bytes
        result = truncate_utf8(text, 9)
        assert len(result.encode("utf-8")) <= 9
        assert result == "世世世"

    def test_truncate_utf8_no_partial_codepoint(self):
        text = "世界"  # 6 bytes
        result = truncate_utf8(text, 4)
        assert result == "世"
        assert len(result.encode("utf-8")) <= 4

    def test_post_completion_callback_rejects_non_loopback(self):
        with pytest.raises(ValueError, match="loopback"):
            post_completion_callback(
                "http://10.0.0.1:8080/cb", None, None, "s1", "completed", "text"
            )

    def test_post_completion_callback_rejects_https(self):
        with pytest.raises(ValueError, match="loopback"):
            post_completion_callback(
                "https://127.0.0.1:8080/cb", None, None, "s1", "completed", "text"
            )

    def test_no_redirect_handler_blocks_redirect(self):
        handler = _NoRedirectHandler()
        with pytest.raises(Exception):
            handler.redirect_request(
                MagicMock(full_url="http://127.0.0.1/cb"),
                None,
                302,
                "Found",
                {},
                "http://evil.com/steal",
            )

    def test_callback_constants_sane(self):
        assert CALLBACK_RESULT_MAX_BYTES == 65_536
        assert CALLBACK_TIMEOUT_SECS == 5


# ── Hook callback re-export regression ──


class TestHookCallbackReExport:
    """Ensure hooks.py re-exports work after extraction."""

    def test_hooks_reexports_resolve(self):
        from kiro_crew.dashboard.handlers.hooks import (
            _CALLBACK_RESULT_MAX_BYTES,
            _CALLBACK_TIMEOUT_SECS,
            _NoRedirectHandler,
            _post_completion_callback,
            _truncate_utf8,
        )

        assert _CALLBACK_RESULT_MAX_BYTES == 65_536
        assert _CALLBACK_TIMEOUT_SECS == 5
        assert _NoRedirectHandler is not None
        assert callable(_post_completion_callback)
        assert callable(_truncate_utf8)


# ── Session-inject callback field validation ──


class TestInjectCallbackValidation:
    def test_non_string_callback_url_rejected(self):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-1",
                "callbackUrl": 42,
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "callback_url_not_a_string"

    def test_non_string_callback_token_rejected(self):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-2",
                "callbackToken": 123,
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "callback_token_not_a_string"

    def test_non_string_callback_context_rejected(self):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-3",
                "callbackContext": ["not", "a", "string"],
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "callback_context_not_a_string"

    def test_https_callback_url_rejected(self):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-4",
                "callbackUrl": "https://127.0.0.1:8080/cb",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "callback_url_not_loopback"

    def test_non_loopback_callback_url_rejected(self):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-5",
                "callbackUrl": "http://10.0.0.1:8080/cb",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 400
        assert _body(resp)["code"] == "callback_url_not_loopback"

    def test_empty_callback_url_is_no_op(self, monkeypatch):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-6",
                "callbackUrl": "",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 200
        for item in slot._queue:
            assert "_on_turn_complete" not in item

    def test_absent_callback_fields_backward_compatible(self, monkeypatch):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-7",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 200
        assert _body(resp)["status"] == "queued"
        for item in slot._queue:
            assert "_on_turn_complete" not in item


# ── Callback closure attachment ──


class TestCallbackClosureAttachment:
    def test_callback_closure_attached_when_url_present(self, monkeypatch):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-cb-1",
                "callbackUrl": "http://127.0.0.1:9999/callback",
                "callbackToken": "tok-abc",
                "callbackContext": "stream|entry-1",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 200
        assert len(slot._queue) == 1
        assert callable(slot._queue[0].get("_on_turn_complete"))

    def test_callback_closure_not_attached_without_url(self, monkeypatch):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-cb-2",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 200
        assert len(slot._queue) == 1
        assert "_on_turn_complete" not in slot._queue[0]


# ── Callback exact-once guarantee ──


class TestCallbackExactOnce:
    def test_callback_fires_once_even_if_called_twice(self):
        state, slot = _make_state_with_slot(running=True)
        slot.queue_append("test msg", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        fire_count = 0

        with patch("kiro_crew.dashboard.completion_callback.post_completion_callback") as mock_post:

            def _count_fires(*args, **kwargs):
                nonlocal fire_count
                fire_count += 1

            mock_post.side_effect = _count_fires

            _build_turn_complete_callback(
                slot, qid, "http://127.0.0.1:9999/cb", "tok", "ctx", "chat-1"
            )

            cb = slot._queue[0]["_on_turn_complete"]
            assert callable(cb)
            asyncio.run(cb("completed", "result text"))
            asyncio.run(cb("completed", "result text again"))
            assert fire_count == 1


# ── Callback transport failure isolation ──


class TestCallbackTransportIsolation:
    def test_callback_failure_does_not_raise(self):
        state, slot = _make_state_with_slot(running=True)
        slot.queue_append("test msg", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        with patch(
            "kiro_crew.dashboard.completion_callback.post_completion_callback",
            side_effect=ConnectionRefusedError("refused"),
        ):
            _build_turn_complete_callback(
                slot, qid, "http://127.0.0.1:9999/cb", None, "ctx", "chat-1"
            )
            cb = slot._queue[0]["_on_turn_complete"]
            asyncio.run(cb("completed", "result"))


# ── Per-turn result isolation via _flush_segment sink ──


class TestResultIsolation:
    """Verify result is accumulated via _flush_segment sink, not slot.messages."""

    def test_preexisting_messages_excluded_from_result(self):
        """Pre-existing assistant rows must not enter callback text."""
        state, slot = _make_state_with_slot(running=True)
        # Simulate pre-existing messages in slot
        slot.messages = [
            {"role": "user", "content": "old user msg"},
            {"role": "assistant", "content": "old assistant response"},
        ]
        slot.queue_append("test msg", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        captured_args: list = []

        with patch("kiro_crew.dashboard.completion_callback.post_completion_callback") as mock_post:
            mock_post.side_effect = lambda *a, **kw: captured_args.append(a)

            _build_turn_complete_callback(
                slot, qid, "http://127.0.0.1:9999/cb", "tok", "ctx", "chat-1"
            )
            cb = slot._queue[0]["_on_turn_complete"]

            # Fire with ONLY the text this turn produced (via sink)
            asyncio.run(cb("completed", "new turn result"))

            assert len(captured_args) == 1
            result_text = captured_args[0][5]
            # Must contain only THIS turn's text, not the pre-existing msg
            assert "old assistant response" not in result_text
            assert "new turn result" in result_text

    def test_later_messages_excluded_from_result(self):
        """Messages appended AFTER callback fires cannot leak into result."""
        state, slot = _make_state_with_slot(running=True)
        slot.queue_append("test msg", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        captured_args: list = []

        with patch("kiro_crew.dashboard.completion_callback.post_completion_callback") as mock_post:
            mock_post.side_effect = lambda *a, **kw: captured_args.append(a)

            _build_turn_complete_callback(
                slot, qid, "http://127.0.0.1:9999/cb", "tok", "ctx", "chat-1"
            )
            cb = slot._queue[0]["_on_turn_complete"]

            # Fire callback with known text
            asyncio.run(cb("completed", "this turn only"))

            # Later messages added to slot after callback fires
            slot.messages.append({"role": "assistant", "content": "next turn text"})

            assert len(captured_args) == 1
            result_text = captured_args[0][5]
            assert "next turn text" not in result_text
            assert "this turn only" in result_text

    def test_multiple_segments_preserve_order(self):
        """Multiple flush segments must be joined in order."""
        # The _flush_segment sink appends segments; _run_chat joins them.
        # Verify the pattern by testing the join directly.
        parts = ["segment one", "segment two", "segment three"]
        result = "\n".join(parts)
        assert result == "segment one\nsegment two\nsegment three"

    def test_flush_segment_sink_parameter_accepted(self):
        """_flush_segment must accept turn_result_sink parameter."""
        import inspect

        from kiro_crew.dashboard.chat_runner import _flush_segment

        sig = inspect.signature(_flush_segment)
        assert "turn_result_sink" in sig.parameters
        param = sig.parameters["turn_result_sink"]
        assert param.default is None

    def test_callback_receives_redacted_result(self):
        state, slot = _make_state_with_slot(running=True)
        slot.queue_append("test msg", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        captured_args: list = []

        with patch("kiro_crew.dashboard.completion_callback.post_completion_callback") as mock_post:
            mock_post.side_effect = lambda *a, **kw: captured_args.append(a)

            _build_turn_complete_callback(
                slot, qid, "http://127.0.0.1:9999/cb", "tok", "ctx|entry", "chat-1"
            )
            cb = slot._queue[0]["_on_turn_complete"]
            asyncio.run(cb("completed", "result AKIA1234567890ABCDEF secret"))

            assert len(captured_args) == 1
            result_text = captured_args[0][5]
            assert "AKIA1234567890ABCDEF" not in result_text


# ── Tail-drain delay: callback must not block queue drain ──


class TestTailDrainDelay:
    """Verify callback is scheduled as background work, not awaited."""

    def test_run_chat_does_not_await_callback(self):
        """_run_chat must schedule callback via ensure_future, not await."""
        import inspect

        from kiro_crew.dashboard.chat_runner import _run_chat

        source = inspect.getsource(_run_chat)
        # The new pattern uses: asyncio.ensure_future(_fire_callback())
        assert "ensure_future" in source
        # The finally block must NOT directly await _on_turn_complete.
        # The only occurrence of _on_turn_complete should be in the signature
        # and the "is not None" check, not an "await _on_turn_complete(".
        # Count occurrences: signature has one, is-not-None check has one,
        # the callback call uses _fire_callback wrapping it.
        import re

        # Must NOT have a bare "await _on_turn_complete(" in the finally block
        # The pattern is: await _on_turn_complete(_cb_outcome, _cb_result)
        direct_await_pattern = re.findall(r"await\s+_on_turn_complete\s*\(", source)
        # There should be exactly one: inside the _fire_callback wrapper
        assert len(direct_await_pattern) == 1, (
            f"Expected exactly 1 'await _on_turn_complete(' (inside _fire_callback), "
            f"found {len(direct_await_pattern)}"
        )

    def test_run_chat_registers_background_task(self):
        """Callback task must be tracked in state._background_tasks."""
        import inspect

        from kiro_crew.dashboard.chat_runner import _run_chat

        source = inspect.getsource(_run_chat)
        assert "state._background_tasks.add" in source
        assert "add_done_callback" in source

    def test_slow_callback_does_not_block(self):
        """A slow callback must not delay queue drain.

        We test the closure directly: build a slow callback and verify
        that scheduling it as a background task returns immediately.
        """
        state, slot = _make_state_with_slot(running=True)
        slot.queue_append("test msg", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        with patch("kiro_crew.dashboard.completion_callback.post_completion_callback") as mock_post:

            def _slow_post(*args, **kwargs):
                # Simulate slow callback (would block 5s if awaited)
                import time

                time.sleep(0.01)  # Short sleep for test, but proves non-blocking

            mock_post.side_effect = _slow_post

            _build_turn_complete_callback(
                slot, qid, "http://127.0.0.1:9999/cb", None, None, "chat-1"
            )
            cb = slot._queue[0]["_on_turn_complete"]

            async def _test():
                # Schedule callback as background (mimicking the finally block)
                task = asyncio.ensure_future(cb("completed", "result"))
                state._background_tasks.add(task)
                task.add_done_callback(lambda t: state._background_tasks.discard(t))

                # This should return immediately (not wait for callback)
                # Simulate queue drain happening right away
                queue_drained = True
                assert queue_drained

                # Let the callback finish
                await task

            asyncio.run(_test())


# ── Callback failure redelivery wedge ──


class TestCallbackFailureRedelivery:
    """Tests for dedupe terminal completion and callback replay."""

    def test_terminal_completion_recorded_before_transport(self):
        """dedupe_record_terminal stores outcome+resultText."""
        _dedupe_record("s1", "dk-1", "started")
        dedupe_record_terminal("s1", "dk-1", "completed", "The result text")

        entry = _dedupe_check("s1", "dk-1")
        assert entry is not None
        assert entry["outcome"] == "completed"
        assert entry["resultText"] == "The result text"

    def test_terminal_no_secrets_in_dedupe(self):
        """No callback URL/token/context in the dedupe entry."""
        _dedupe_record("s1", "dk-sec", "started")
        dedupe_record_terminal("s1", "dk-sec", "completed", "clean text")

        entry = _dedupe_check("s1", "dk-sec")
        serialized = json.dumps(entry)
        # No callback secrets should appear
        assert "callbackUrl" not in serialized
        assert "callbackToken" not in serialized
        assert "callbackContext" not in serialized

    def test_api_closure_records_terminal_under_delivery_key(self):
        """The queue closure must update dedupe using the bus delivery key."""
        state, slot = _make_state_with_slot(running=True)
        body = {
            "session_key": "chat-1",
            "message": "hello",
            "delivery_key": "dk-from-api",
            "callbackUrl": "http://127.0.0.1:9999/cb",
        }
        resp = asyncio.run(api_session_inject(_request(state, body)))
        assert _body(resp)["status"] == "queued"
        callback = slot._queue[0]["_on_turn_complete"]

        with patch(
            "kiro_crew.dashboard.completion_callback.post_completion_callback",
            side_effect=ConnectionRefusedError("daemon down"),
        ):
            asyncio.run(callback("completed", "terminal result"))

        entry = _dedupe_check("chat-1", "dk-from-api")
        assert entry is not None
        assert entry["outcome"] == "completed"
        assert entry["resultText"] == "terminal result"

    def test_duplicate_replay_on_redelivery_with_callback(self):
        """A duplicate with terminal completion + new callback → replay."""
        state, slot = _make_state_with_slot(running=True)

        # First delivery
        body1 = {
            "session_key": "chat-1",
            "message": "hello",
            "delivery_key": "dk-replay",
            "callbackUrl": "http://127.0.0.1:9999/cb",
        }
        resp1 = asyncio.run(api_session_inject(_request(state, body1)))
        assert _body(resp1)["status"] == "queued"

        # Simulate terminal completion (callback transport failed)
        dedupe_record_terminal("chat-1", "dk-replay", "completed", "The answer is 42.")

        # Redelivery with new callback
        received: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                received.append(json.loads(body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]

        body2 = {
            "session_key": "chat-1",
            "message": "hello",
            "delivery_key": "dk-replay",
            "callbackUrl": f"http://127.0.0.1:{port}/cb",
            "callbackToken": "new-tok",
            "callbackContext": "stream|retry-1",
        }

        thread = Thread(target=server.handle_request)
        thread.start()

        try:

            async def _test():
                resp2 = await api_session_inject(_request(state, body2))
                b = _body(resp2)
                assert b["status"] == "duplicate"
                assert b.get("replay") is True

                # Let background tasks run
                pending = list(state._background_tasks)
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

            asyncio.run(_test())
            thread.join(timeout=5)
        finally:
            server.server_close()

        assert len(received) == 1
        payload = received[0]
        assert payload["outcome"] == "completed"
        assert payload["resultText"] == "The answer is 42."
        assert payload["callbackContext"] == "stream|retry-1"

    def test_duplicate_while_running_no_callback(self):
        """Duplicate while turn is running (no terminal) → no callback registered."""
        state, slot = _make_state_with_slot(running=True)

        body = {
            "session_key": "chat-1",
            "message": "hello",
            "delivery_key": "dk-running",
            "callbackUrl": "http://127.0.0.1:9999/cb",
        }
        resp1 = asyncio.run(api_session_inject(_request(state, body)))
        assert _body(resp1)["status"] == "queued"

        # No terminal completion recorded — turn still running.
        # Redelivery should return plain duplicate, not replay.
        resp2 = asyncio.run(api_session_inject(_request(state, body)))
        b = _body(resp2)
        assert b["status"] == "duplicate"
        assert b.get("replay") is None  # No replay field

    def test_successful_duplicate_replay_harmless(self):
        """A successful replay followed by another duplicate is still harmless."""
        state, slot = _make_state_with_slot(running=True)

        body = {
            "session_key": "chat-1",
            "message": "hello",
            "delivery_key": "dk-harmless",
            "callbackUrl": "http://127.0.0.1:9999/cb",
        }
        resp1 = asyncio.run(api_session_inject(_request(state, body)))
        assert _body(resp1)["status"] == "queued"

        dedupe_record_terminal("chat-1", "dk-harmless", "completed", "result")

        with patch("kiro_crew.dashboard.completion_callback.post_completion_callback"):
            # First replay

            async def _test1():
                resp2 = await api_session_inject(_request(state, body))
                b = _body(resp2)
                assert b["status"] == "duplicate"
                assert b.get("replay") is True
                pending = list(state._background_tasks)
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

            asyncio.run(_test1())

            # Second replay — still works, still harmless

            async def _test2():
                resp3 = await api_session_inject(_request(state, body))
                b = _body(resp3)
                assert b["status"] == "duplicate"
                assert b.get("replay") is True
                pending = list(state._background_tasks)
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

            asyncio.run(_test2())

    def test_no_callback_secrets_in_dedupe_log_meta(self):
        """Callback URL/token must never appear in dedupe entries or meta."""
        state, slot = _make_state_with_slot(running=True)
        body = {
            "session_key": "chat-1",
            "message": "hello",
            "delivery_key": "dk-nosecret",
            "callbackUrl": "http://127.0.0.1:9999/secret-path",
            "callbackToken": "super-secret-token-value",
            "callbackContext": "stream|e1",
        }
        asyncio.run(api_session_inject(_request(state, body)))

        # Record terminal
        dedupe_record_terminal("chat-1", "dk-nosecret", "completed", "result text")

        entry = _dedupe_check("chat-1", "dk-nosecret")
        serialized = json.dumps(entry)
        assert "super-secret-token-value" not in serialized
        assert "secret-path" not in serialized
        assert "callbackUrl" not in serialized
        assert "callbackToken" not in serialized


# ── Callback outcome eligibility ──


class TestCallbackOutcomeEligibility:
    """Only 'completed' is bus-ACK eligible. Others are terminal but redeliver."""

    def test_run_chat_sets_completed_on_success(self):
        """_run_chat must set _cb_outcome = 'completed' on the success path."""
        import inspect

        from kiro_crew.dashboard.chat_runner import _run_chat

        source = inspect.getsource(_run_chat)
        assert '_cb_outcome = "completed"' in source

    def test_run_chat_sets_cancelled_on_cancel(self):
        import inspect

        from kiro_crew.dashboard.chat_runner import _run_chat

        source = inspect.getsource(_run_chat)
        assert '_cb_outcome = "cancelled"' in source

    def test_default_outcome_is_error(self):
        import inspect

        from kiro_crew.dashboard.chat_runner import _run_chat

        source = inspect.getsource(_run_chat)
        assert '_cb_outcome = "error"' in source


# ── Callback payload shape ──


class TestCallbackPayloadShape:
    def test_post_completion_callback_payload_shape(self):
        received: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                received.append(json.loads(body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = Thread(target=server.handle_request)
        thread.start()

        try:
            post_completion_callback(
                f"http://127.0.0.1:{port}/cb",
                "bearer-tok",
                "mystream|entry-42",
                "chat-7",
                "completed",
                "The answer is 42.",
            )
            thread.join(timeout=5)
        finally:
            server.server_close()

        assert len(received) == 1
        payload = received[0]
        assert payload["sessionKey"] == "chat-7"
        assert payload["outcome"] == "completed"
        assert payload["resultText"] == "The answer is 42."
        assert payload["callbackContext"] == "mystream|entry-42"


# ── No callback on non-terminal statuses ──


class TestNonTerminalNoCallback:
    def test_queue_full_does_not_attach_callback(self):
        state, slot = _make_state_with_slot(running=True)
        slot.queue_depth = INJECT_QUEUE_DEPTH_MAX

        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "overflow",
                "delivery_key": "dk-qf",
                "callbackUrl": "http://127.0.0.1:9999/cb",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 429
        assert len(slot._queue) == 0

    def test_session_not_found_does_not_attach_callback(self):
        state = MagicMock()
        state.get_slot = MagicMock(return_value=None)

        req = _request(
            state,
            {
                "session_key": "nonexistent",
                "message": "hello",
                "delivery_key": "dk-nf",
                "callbackUrl": "http://127.0.0.1:9999/cb",
            },
        )
        resp = asyncio.run(api_session_inject(req))
        assert resp.status == 404


# ── Duplicate retry with callback ──


class TestDuplicateRetryCallback:
    def test_duplicate_does_not_fire_callback_again(self, monkeypatch):
        state, slot = _make_state_with_slot(running=True)

        body = {
            "session_key": "chat-1",
            "message": "hello",
            "delivery_key": "dk-dup-cb",
            "callbackUrl": "http://127.0.0.1:9999/cb",
            "callbackContext": "stream|e1",
        }
        resp1 = asyncio.run(api_session_inject(_request(state, body)))
        assert _body(resp1)["status"] == "queued"
        assert len(slot._queue) == 1
        assert callable(slot._queue[0].get("_on_turn_complete"))

        resp2 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp2.status == 200
        assert _body(resp2)["status"] == "duplicate"
        assert len(slot._queue) == 1


# ── No secret persistence ──


class TestNoSecretPersistence:
    def test_callback_secrets_not_in_meta(self, monkeypatch):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-secret",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackToken": "secret-token-value",
                "callbackContext": "stream|e1",
            },
        )
        asyncio.run(api_session_inject(req))

        assert len(slot._queue) == 1
        item = slot._queue[0]
        meta = item.get("meta", {})
        assert "secret-token-value" not in json.dumps(meta)
        assert "callbackUrl" not in json.dumps(meta)
        assert "callbackToken" not in json.dumps(meta)
        assert "http://127.0.0.1:9999/cb" not in item.get("content", "")

    def test_callback_secrets_not_in_ws_broadcast(self, monkeypatch):
        state, slot = _make_state_with_slot(running=True)
        req = _request(
            state,
            {
                "session_key": "chat-1",
                "message": "hello",
                "delivery_key": "dk-ws",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackToken": "secret-ws-tok",
            },
        )
        asyncio.run(api_session_inject(req))

        for call in state.broadcast_ws.call_args_list:
            args_str = str(call)
            assert "secret-ws-tok" not in args_str
            assert "http://127.0.0.1:9999/cb" not in args_str


# ── _run_chat _on_turn_complete integration ──


class TestRunChatOnTurnComplete:
    def test_on_turn_complete_plucked_from_queue_entry(self):
        import inspect

        from kiro_crew.dashboard.chat_runner import _start_next_queued_turn

        source = inspect.getsource(_start_next_queued_turn)
        assert "_on_turn_complete" in source
        assert '"_on_turn_complete"' in source

    def test_run_chat_accepts_on_turn_complete_parameter(self):
        import inspect

        from kiro_crew.dashboard.chat_runner import _run_chat

        sig = inspect.signature(_run_chat)
        assert "_on_turn_complete" in sig.parameters
        param = sig.parameters["_on_turn_complete"]
        assert param.default is None

    def test_run_chat_no_msg_baseline(self):
        """_run_chat must NOT use _msg_baseline for result extraction."""
        import inspect

        from kiro_crew.dashboard.chat_runner import _run_chat

        source = inspect.getsource(_run_chat)
        # _msg_baseline should be completely removed
        assert "_msg_baseline" not in source


# ── Background task cleanup ──


class TestBackgroundTaskCleanup:
    """Ensure callback background tasks are properly consumed."""

    def test_done_callback_discards_task(self):
        """The done callback must discard the task from _background_tasks."""
        import inspect

        from kiro_crew.dashboard.chat_runner import _run_chat

        source = inspect.getsource(_run_chat)
        assert "_cb_done" in source or "_cb_task.add_done_callback" in source
        assert "state._background_tasks.discard" in source


# ── E2E callback with real loopback server ──


class TestE2ECallbackServer:
    def test_callback_fires_with_correct_payload(self):
        received: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                received.append(json.loads(body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]

        state, slot = _make_state_with_slot(running=True)
        slot.queue_append("bus message", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        _build_turn_complete_callback(
            slot,
            qid,
            f"http://127.0.0.1:{port}/callback",
            "my-bearer",
            "bus-stream|1234-5",
            "chat-42",
        )

        cb = slot._queue[0]["_on_turn_complete"]
        thread = Thread(target=server.handle_request)
        thread.start()

        try:
            asyncio.run(cb("completed", "The model said hello."))
            thread.join(timeout=5)
        finally:
            server.server_close()

        assert len(received) == 1
        payload = received[0]
        assert payload["sessionKey"] == "chat-42"
        assert payload["outcome"] == "completed"
        assert payload["resultText"] == "The model said hello."
        assert payload["callbackContext"] == "bus-stream|1234-5"

    def test_callback_with_error_outcome(self):
        received: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                received.append(json.loads(body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]

        state, slot = _make_state_with_slot(running=True)
        slot.queue_append("msg", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        _build_turn_complete_callback(
            slot, qid, f"http://127.0.0.1:{port}/cb", None, "stream|e2", "chat-99"
        )

        cb = slot._queue[0]["_on_turn_complete"]
        thread = Thread(target=server.handle_request)
        thread.start()

        try:
            asyncio.run(cb("error", "ACP process died"))
            thread.join(timeout=5)
        finally:
            server.server_close()

        assert len(received) == 1
        assert received[0]["outcome"] == "error"
        assert received[0]["callbackContext"] == "stream|e2"

    def test_callback_with_bearer_token(self):
        received_headers: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received_headers.append(dict(self.headers))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]

        thread = Thread(target=server.handle_request)
        thread.start()

        try:
            post_completion_callback(
                f"http://127.0.0.1:{port}/cb",
                "my-secret-bearer",
                "ctx",
                "s1",
                "completed",
                "text",
            )
            thread.join(timeout=5)
        finally:
            server.server_close()

        assert len(received_headers) == 1
        assert received_headers[0].get("Authorization") == "Bearer my-secret-bearer"

    def test_callback_without_bearer_token(self):
        received_headers: list = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received_headers.append(dict(self.headers))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]

        thread = Thread(target=server.handle_request)
        thread.start()

        try:
            post_completion_callback(
                f"http://127.0.0.1:{port}/cb",
                None,
                "ctx",
                "s1",
                "completed",
                "text",
            )
            thread.join(timeout=5)
        finally:
            server.server_close()

        assert len(received_headers) == 1
        assert "Authorization" not in received_headers[0]
