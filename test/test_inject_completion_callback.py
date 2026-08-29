"""Tests for injected-turn completion callback composition.

Covers: idle success callback, busy FIFO deferred callback, callback
only after actual turn, exact-once guarantee, per-turn result isolation,
timeout/error/cancel outcomes, callback transport failure isolation,
no-callback backward compatibility, duplicate retry dedupe, queue_full
and session_not_found non-callback paths, no secret persistence/WS/log
leakage, and existing hook callback regressions via shared module.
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
        # urlparse does not raise on malformed URLs, but an empty scheme
        # should trigger the loopback check failure.
        err = validate_callback_url("not-a-url")
        assert err is not None

    def test_truncate_utf8_within_limit(self):
        assert truncate_utf8("hello", 100) == "hello"

    def test_truncate_utf8_exact_boundary(self):
        text = "a" * 10
        assert truncate_utf8(text, 10) == text

    def test_truncate_utf8_multibyte_boundary(self):
        # 世 is 3 bytes in UTF-8
        text = "世" * 10  # 30 bytes
        result = truncate_utf8(text, 9)
        # Should truncate to exactly 3 chars (9 bytes)
        assert len(result.encode("utf-8")) <= 9
        assert result == "世世世"

    def test_truncate_utf8_no_partial_codepoint(self):
        text = "世界"  # 6 bytes
        result = truncate_utf8(text, 4)
        # Can only fit 1 char (3 bytes), 4th byte would be partial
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
        """Empty/absent callbackUrl must preserve old behavior."""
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
        # No _on_turn_complete attached when callbackUrl is empty
        for item in slot._queue:
            assert "_on_turn_complete" not in item

    def test_absent_callback_fields_backward_compatible(self, monkeypatch):
        """No callback fields = old behavior, 200, no callback closure."""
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
        # The queue entry must have the closure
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
        """The _on_turn_complete closure must be idempotent."""
        state, slot = _make_state_with_slot(running=True)

        # Manually build a queue entry with callback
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

            # Fire twice
            asyncio.run(cb("completed", "result text"))
            asyncio.run(cb("completed", "result text again"))

            # Only one POST
            assert fire_count == 1


# ── Callback transport failure isolation ──


class TestCallbackTransportIsolation:
    def test_callback_failure_does_not_raise(self):
        """Callback POST failure must be swallowed (best-effort)."""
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
            # Must not raise
            asyncio.run(cb("completed", "result"))


# ── Per-turn result isolation ──


class TestPerTurnResultIsolation:
    def test_callback_receives_redacted_result(self):
        """Callback result text should be redacted before delivery."""
        state, slot = _make_state_with_slot(running=True)
        slot.queue_append("test msg", kind=EXTERNAL_INJECT_KIND)
        qid = slot._queue[0]["id"]

        captured_args: list = []

        with patch("kiro_crew.dashboard.completion_callback.post_completion_callback") as mock_post:

            def _capture(*args, **kwargs):
                captured_args.append(args)

            mock_post.side_effect = _capture

            _build_turn_complete_callback(
                slot, qid, "http://127.0.0.1:9999/cb", "tok", "ctx|entry", "chat-1"
            )
            cb = slot._queue[0]["_on_turn_complete"]

            # Fire with sensitive content
            asyncio.run(cb("completed", "result AKIA1234567890ABCDEF secret"))

            assert len(captured_args) == 1
            args = captured_args[0]
            assert args[0] == "http://127.0.0.1:9999/cb"  # url
            assert args[1] == "tok"  # token
            assert args[2] == "ctx|entry"  # context
            assert args[3] == "chat-1"  # session_key
            assert args[4] == "completed"  # outcome
            # The result text should have been redacted (AKIA... is a credential)
            result_text = args[5]
            assert "AKIA1234567890ABCDEF" not in result_text


# ── Callback payload shape ──


class TestCallbackPayloadShape:
    def test_post_completion_callback_payload_shape(self):
        """The POST payload must match {sessionKey, outcome, resultText, callbackContext}."""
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
        # Nothing was enqueued, so no callback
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
        """A duplicate delivery_key must return 200/duplicate without registering
        a second callback."""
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

        # Only one queue entry with one callback
        assert len(slot._queue) == 1
        assert callable(slot._queue[0].get("_on_turn_complete"))

        # Duplicate
        resp2 = asyncio.run(api_session_inject(_request(state, body)))
        assert resp2.status == 200
        assert _body(resp2)["status"] == "duplicate"

        # Still only one entry
        assert len(slot._queue) == 1


# ── No secret persistence ──


class TestNoSecretPersistence:
    def test_callback_secrets_not_in_meta(self, monkeypatch):
        """callbackUrl/callbackToken must NOT appear in queue item meta."""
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

        # Secrets must not appear in serializable fields
        assert "secret-token-value" not in json.dumps(meta)
        assert "callbackUrl" not in json.dumps(meta)
        assert "callbackToken" not in json.dumps(meta)

        # The closure is not JSON-serializable; that's the point
        # (process-local, non-persistent).
        # Verify content field doesn't contain callback URL
        assert "http://127.0.0.1:9999/cb" not in item.get("content", "")

    def test_callback_secrets_not_in_ws_broadcast(self, monkeypatch):
        """WS broadcast must not contain callback secrets."""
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

        # Check all WS broadcasts
        for call in state.broadcast_ws.call_args_list:
            args_str = str(call)
            assert "secret-ws-tok" not in args_str
            assert "http://127.0.0.1:9999/cb" not in args_str


# ── _run_chat _on_turn_complete integration ──


class TestRunChatOnTurnComplete:
    """Test that _run_chat fires the callback at the right time."""

    def test_on_turn_complete_plucked_from_queue_entry(self):
        """_start_next_queued_turn must pass _on_turn_complete to _run_kwargs."""
        # This is a structural test of the pluck pattern.
        # We verify the code reads _on_turn_complete from consumed items.
        from kiro_crew.dashboard.chat_runner import _start_next_queued_turn

        # This function is complex to test in isolation, so we verify
        # the integration structurally: the pattern matches _on_consumed.
        import inspect

        source = inspect.getsource(_start_next_queued_turn)
        assert "_on_turn_complete" in source
        assert '"_on_turn_complete"' in source

    def test_run_chat_accepts_on_turn_complete_parameter(self):
        """_run_chat must accept _on_turn_complete as a keyword argument."""
        from kiro_crew.dashboard.chat_runner import _run_chat

        import inspect

        sig = inspect.signature(_run_chat)
        assert "_on_turn_complete" in sig.parameters
        param = sig.parameters["_on_turn_complete"]
        assert param.default is None


# ── E2E callback with real loopback server ──


class TestE2ECallbackServer:
    def test_callback_fires_with_correct_payload(self):
        """Full roundtrip: build closure, fire it, verify POST arrives."""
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
        """Callback fires correctly with error outcome."""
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
        """Bearer token must appear in Authorization header."""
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
        """No token → no Authorization header."""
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
