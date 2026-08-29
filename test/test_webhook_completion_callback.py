"""Tests for the webhook completion-callback extension.

Covers: validation of callbackUrl / callbackToken / callbackContext fields,
loopback enforcement, the _post_completion_callback helper, end-to-end callback
firing on success / timeout / error, backward compatibility when no callback
fields are present, and security (result sanitization before callback).
"""

from __future__ import annotations

import asyncio
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp.test_utils import make_mocked_request

from kiro_crew import webhooks
from kiro_crew.dashboard.handlers import hooks as H

# ── Fixtures ──


@pytest.fixture()
def wired(tmp_path, monkeypatch):
    """Point both webhook stores and hooks.json at a temp dir."""
    monkeypatch.setattr(webhooks, "config_dir", lambda: Path(tmp_path))
    monkeypatch.setattr(H, "_HOOK_STORE_PATH", Path(tmp_path) / "hooks.json")
    monkeypatch.setattr(H, "_sel", lambda: MagicMock())
    monkeypatch.setattr(H, "_legacy_hook_token", lambda: "")
    monkeypatch.setattr(
        H, "_installed_agent_names", lambda: {"kirocrew", "code-reviewer", "oncall"}
    )
    webhooks._reset_auth_throttle()
    webhooks._reset_signature_replay()
    H._reset_hook_inflight()
    yield Path(tmp_path)
    webhooks._reset_auth_throttle()
    webhooks._reset_signature_replay()
    H._reset_hook_inflight()


def _enable_webhooks(wired_path: Path, *, with_secret: bool = False):
    """Create a webhook token in the test store.

    Returns (raw_token, signing_secret, entry) from the store.
    """
    ts = webhooks.token_store()
    raw, secret, entry = ts.create("test")
    return raw, secret, entry


def _req(
    method: str,
    path: str,
    body=None,
    headers=None,
    sign_with: str | None = None,
    timestamp: int | None = None,
):
    """Build a mocked request with raw body matching parsed body."""
    hdrs = dict(headers or {})
    raw = b"" if body is None else json.dumps(body).encode("utf-8")
    if sign_with is not None:
        stamp = int(time.time()) if timestamp is None else timestamp
        hdrs[webhooks.TIMESTAMP_HEADER] = str(stamp)
        hdrs[webhooks.SIGNATURE_HEADER] = webhooks.sign_payload(sign_with, stamp, raw)
    req = make_mocked_request(method, path, match_info={}, headers=hdrs)
    req.app["state"] = MagicMock()
    req.app.get = lambda key, default=None: {"port": 6776}.get(key, default)
    req.read = AsyncMock(return_value=raw)
    if body is not None:
        req.json = AsyncMock(return_value=body)
    else:
        req.json = AsyncMock(side_effect=ValueError("no body"))
    return req


async def _payload(resp):
    return json.loads(resp.body.decode("utf-8"))


# ── Validation tests ──


class TestCallbackValidation:
    @pytest.mark.asyncio
    async def test_rejects_non_string_callback_url(self, wired):
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:test",
                "callbackUrl": 42,
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        resp = await H.api_hooks_agent(req)
        assert resp.status == 400
        data = await _payload(resp)
        assert data["code"] == "callback_url_not_a_string"

    @pytest.mark.asyncio
    async def test_rejects_https_callback_url(self, wired):
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:test",
                "callbackUrl": "https://127.0.0.1:8080/cb",
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        resp = await H.api_hooks_agent(req)
        assert resp.status == 400
        data = await _payload(resp)
        assert data["code"] == "callback_url_not_loopback"

    @pytest.mark.asyncio
    async def test_rejects_non_loopback_callback_url(self, wired):
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:test",
                "callbackUrl": "http://10.0.0.1:8080/cb",
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        resp = await H.api_hooks_agent(req)
        assert resp.status == 400
        data = await _payload(resp)
        assert data["code"] == "callback_url_not_loopback"

    @pytest.mark.asyncio
    async def test_rejects_non_string_callback_token(self, wired):
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:test",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackToken": 123,
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        resp = await H.api_hooks_agent(req)
        assert resp.status == 400
        data = await _payload(resp)
        assert data["code"] == "callback_token_not_a_string"

    @pytest.mark.asyncio
    async def test_accepts_valid_loopback_url(self, wired):
        """Valid callback fields pass validation and reach the accepted path."""
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:cbtest",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackToken": "tok",
                "callbackContext": "ctx123",
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        # Mock _run_hook_agent to avoid actually running the agent
        with patch.object(H, "_run_hook_agent", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = None
            with patch("asyncio.create_task") as mock_ct:
                mock_ct.return_value = MagicMock()
                mock_ct.return_value.add_done_callback = MagicMock()
                resp = await H.api_hooks_agent(req)

        assert resp.status == 200
        data = await _payload(resp)
        assert data["status"] == "accepted"

    @pytest.mark.asyncio
    async def test_accepts_localhost(self, wired):
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:localhost-test",
                "callbackUrl": "http://localhost:9999/cb",
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        with patch("asyncio.create_task") as mock_ct:
            mock_ct.return_value = MagicMock()
            mock_ct.return_value.add_done_callback = MagicMock()
            resp = await H.api_hooks_agent(req)
        assert resp.status == 200

    @pytest.mark.asyncio
    async def test_accepts_ipv6_loopback(self, wired):
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:ipv6-test",
                "callbackUrl": "http://[::1]:9999/cb",
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        with patch("asyncio.create_task") as mock_ct:
            mock_ct.return_value = MagicMock()
            mock_ct.return_value.add_done_callback = MagicMock()
            resp = await H.api_hooks_agent(req)
        assert resp.status == 200


# ── Backward compatibility ──


class TestCallbackBackwardCompat:
    @pytest.mark.asyncio
    async def test_no_callback_fields_still_accepted(self, wired):
        """Requests without callback fields are unchanged."""
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={"message": "hello", "sessionKey": "hook:compat"},
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        with patch("asyncio.create_task") as mock_ct:
            mock_ct.return_value = MagicMock()
            mock_ct.return_value.add_done_callback = MagicMock()
            resp = await H.api_hooks_agent(req)
        assert resp.status == 200
        data = await _payload(resp)
        assert data["status"] == "accepted"


# ── _post_completion_callback helper tests ──


class TestPostCompletionCallback:
    def test_rejects_non_loopback(self):
        """Defense-in-depth: helper also refuses non-loopback."""
        with pytest.raises(ValueError, match="loopback"):
            H._post_completion_callback(
                "http://10.0.0.1:8080/cb", None, None, "hook:x", "completed", "result"
            )

    def test_posts_to_loopback_server(self):
        """Posts JSON payload to a real loopback server."""
        received: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length))
                received.append(
                    {
                        "body": body,
                        "auth": self.headers.get("Authorization"),
                        "content_type": self.headers.get("Content-Type"),
                    }
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass  # suppress

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        try:
            H._post_completion_callback(
                f"http://127.0.0.1:{port}/cb",
                "mytoken",
                "ctx456",
                "hook:test-key",
                "completed",
                "result text here",
            )
        finally:
            server.server_close()
            thread.join(timeout=5)

        assert len(received) == 1
        req = received[0]
        assert req["content_type"] == "application/json"
        assert req["auth"] == "Bearer mytoken"
        body = req["body"]
        assert body["sessionKey"] == "hook:test-key"
        assert body["outcome"] == "completed"
        assert body["resultText"] == "result text here"
        assert body["callbackContext"] == "ctx456"

    def test_truncates_result_text(self):
        """Result text is capped at _CALLBACK_RESULT_MAX_BYTES."""
        received: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                received.append(json.loads(self.rfile.read(length)))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        try:
            huge = "x" * (H._CALLBACK_RESULT_MAX_BYTES + 1000)
            H._post_completion_callback(
                f"http://127.0.0.1:{port}/cb", None, None, "hook:k", "completed", huge
            )
        finally:
            server.server_close()
            thread.join(timeout=5)

        assert len(received) == 1
        assert len(received[0]["resultText"]) == H._CALLBACK_RESULT_MAX_BYTES

    def test_no_auth_header_when_token_none(self):
        """No Authorization header when callbackToken is None."""
        received: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                self.rfile.read(length)
                received.append({"auth": self.headers.get("Authorization")})
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        try:
            H._post_completion_callback(
                f"http://127.0.0.1:{port}/cb", None, None, "hook:k", "completed", "r"
            )
        finally:
            server.server_close()
            thread.join(timeout=5)

        assert len(received) == 1
        assert received[0]["auth"] is None


# ── End-to-end callback firing in _run_hook_agent ──


class TestCallbackEndToEnd:
    @pytest.mark.asyncio
    async def test_callback_fires_on_success(self, wired):
        """Callback is POSTed after a successful hook turn."""
        state = MagicMock(spec=H.DashboardState)
        state.sessions = MagicMock()
        state.sessions.get_or_create = AsyncMock(return_value=(MagicMock(), True, False))
        state.sessions.record_success = MagicMock()
        state.sessions.record_failure = AsyncMock()
        state.sessions.release = MagicMock()
        state.sessions.reset = AsyncMock()
        state.slack_client = None
        state.owner_id = None

        # Mock the inner turn
        with (
            patch.object(
                H,
                "_run_hook_inner",
                new_callable=AsyncMock,
                return_value="agent response",
            ),
            patch.object(
                H,
                "_load_hook_context",
                return_value="",
            ),
            patch.object(
                H,
                "_post_completion_callback",
            ) as mock_cb,
            patch(
                "kiro_crew.webhooks.run_store",
            ) as mock_rs,
        ):
            mock_rs.return_value.record = MagicMock()
            await H._run_hook_agent(
                state,
                "hook:cb-test",
                "hello",
                "Test",
                None,
                False,
                60,
                callback_url="http://127.0.0.1:8080/cb",
                callback_token="tok",
                callback_context="ctx",
            )

        mock_cb.assert_called_once()
        args = mock_cb.call_args
        assert args[0][0] == "http://127.0.0.1:8080/cb"
        assert args[0][1] == "tok"
        assert args[0][2] == "ctx"
        assert args[0][3] == "hook:cb-test"
        assert args[0][4] == "completed"
        assert "agent response" in args[0][5]

    @pytest.mark.asyncio
    async def test_callback_fires_on_timeout(self, wired):
        """Callback is POSTed with outcome=timeout after a timeout."""
        state = MagicMock(spec=H.DashboardState)
        state.sessions = MagicMock()
        state.sessions.record_failure = AsyncMock()
        state.sessions.release = MagicMock()
        state.sessions.reset = AsyncMock()
        state.slack_client = None
        state.owner_id = None

        async def slow_inner(*a, **kw):
            await asyncio.sleep(10)
            return ""

        with (
            patch.object(H, "_run_hook_inner", side_effect=slow_inner),
            patch.object(H, "_load_hook_context", return_value=""),
            patch.object(H, "_post_completion_callback") as mock_cb,
            patch("kiro_crew.webhooks.run_store") as mock_rs,
        ):
            mock_rs.return_value.record = MagicMock()
            await H._run_hook_agent(
                state,
                "hook:timeout-test",
                "hello",
                "Test",
                None,
                False,
                1,  # 1-second timeout
                callback_url="http://127.0.0.1:8080/cb",
                callback_context="toctx",
            )

        mock_cb.assert_called_once()
        assert mock_cb.call_args[0][4] == "timeout"
        assert mock_cb.call_args[0][2] == "toctx"

    @pytest.mark.asyncio
    async def test_callback_fires_on_error(self, wired):
        """Callback is POSTed with outcome=error after an exception."""
        state = MagicMock(spec=H.DashboardState)
        state.sessions = MagicMock()
        state.sessions.record_failure = AsyncMock()
        state.sessions.release = MagicMock()
        state.sessions.reset = AsyncMock()
        state.slack_client = None
        state.owner_id = None

        with (
            patch.object(H, "_run_hook_inner", side_effect=RuntimeError("boom")),
            patch.object(H, "_load_hook_context", return_value=""),
            patch.object(H, "_post_completion_callback") as mock_cb,
            patch("kiro_crew.webhooks.run_store") as mock_rs,
        ):
            mock_rs.return_value.record = MagicMock()
            await H._run_hook_agent(
                state,
                "hook:err-test",
                "hello",
                "Test",
                None,
                False,
                60,
                callback_url="http://127.0.0.1:8080/cb",
            )

        mock_cb.assert_called_once()
        assert mock_cb.call_args[0][4] == "error"

    @pytest.mark.asyncio
    async def test_no_callback_when_url_not_provided(self, wired):
        """No callback attempt when callbackUrl is None."""
        state = MagicMock(spec=H.DashboardState)
        state.sessions = MagicMock()
        state.sessions.get_or_create = AsyncMock(return_value=(MagicMock(), True, False))
        state.sessions.record_success = MagicMock()
        state.sessions.record_failure = AsyncMock()
        state.sessions.release = MagicMock()
        state.sessions.reset = AsyncMock()
        state.slack_client = None
        state.owner_id = None

        with (
            patch.object(H, "_run_hook_inner", new_callable=AsyncMock, return_value="ok"),
            patch.object(H, "_load_hook_context", return_value=""),
            patch.object(H, "_post_completion_callback") as mock_cb,
            patch("kiro_crew.webhooks.run_store") as mock_rs,
        ):
            mock_rs.return_value.record = MagicMock()
            await H._run_hook_agent(state, "hook:no-cb", "hello", "Test", None, False, 60)

        mock_cb.assert_not_called()

    @pytest.mark.asyncio
    async def test_callback_failure_does_not_fail_turn(self, wired):
        """A failing callback does not raise; the turn still completes."""
        state = MagicMock(spec=H.DashboardState)
        state.sessions = MagicMock()
        state.sessions.get_or_create = AsyncMock(return_value=(MagicMock(), True, False))
        state.sessions.record_success = MagicMock()
        state.sessions.record_failure = AsyncMock()
        state.sessions.release = MagicMock()
        state.sessions.reset = AsyncMock()
        state.slack_client = None
        state.owner_id = None

        with (
            patch.object(H, "_run_hook_inner", new_callable=AsyncMock, return_value="ok"),
            patch.object(H, "_load_hook_context", return_value=""),
            patch.object(
                H, "_post_completion_callback", side_effect=ConnectionRefusedError("down")
            ),
            patch("kiro_crew.webhooks.run_store") as mock_rs,
        ):
            mock_rs.return_value.record = MagicMock()
            # Should NOT raise
            await H._run_hook_agent(
                state,
                "hook:fail-cb",
                "hello",
                "Test",
                None,
                False,
                60,
                callback_url="http://127.0.0.1:8080/cb",
            )

        # Run store should still be called (turn completed)
        mock_rs.return_value.record.assert_called_once()


# ── Security: result sanitization ──


class TestCallbackSanitization:
    @pytest.mark.asyncio
    async def test_callback_receives_redacted_text(self, wired):
        """Callback result text passes through redaction before being sent."""
        state = MagicMock(spec=H.DashboardState)
        state.sessions = MagicMock()
        state.sessions.get_or_create = AsyncMock(return_value=(MagicMock(), True, False))
        state.sessions.record_success = MagicMock()
        state.sessions.record_failure = AsyncMock()
        state.sessions.release = MagicMock()
        state.sessions.reset = AsyncMock()
        state.slack_client = None
        state.owner_id = None

        result_with_secret = "key=AKIAIOSFODNN7EXAMPLE and result"

        with (
            patch.object(
                H,
                "_run_hook_inner",
                new_callable=AsyncMock,
                return_value=result_with_secret,
            ),
            patch.object(H, "_load_hook_context", return_value=""),
            patch.object(H, "_post_completion_callback") as mock_cb,
            patch("kiro_crew.webhooks.run_store") as mock_rs,
        ):
            mock_rs.return_value.record = MagicMock()
            await H._run_hook_agent(
                state,
                "hook:redact-test",
                "hello",
                "Test",
                None,
                False,
                60,
                callback_url="http://127.0.0.1:8080/cb",
            )

        mock_cb.assert_called_once()
        cb_result = mock_cb.call_args[0][5]
        # The AKIA key should be redacted
        assert "AKIAIOSFODNN7EXAMPLE" not in cb_result


# ── Hardening: redirect prevention (SSRF) ──


class TestCallbackNoRedirect:
    """Verify that the callback helper refuses HTTP redirects.

    A loopback server that 302s to a non-loopback destination must not leak the
    payload or the auth header off-host.
    """

    def test_redirect_to_external_blocked(self):
        """A 302 from loopback to an external URL raises instead of following."""
        import urllib.error

        class RedirectHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), RedirectHandler)
        port = server.server_address[1]
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        try:
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                H._post_completion_callback(
                    f"http://127.0.0.1:{port}/cb",
                    "secret-token",
                    None,
                    "hook:ssrf",
                    "completed",
                    "sensitive data",
                )
            assert exc_info.value.code == 302
            assert "blocked by policy" in str(exc_info.value)
        finally:
            server.server_close()
            thread.join(timeout=5)

    def test_redirect_to_loopback_also_blocked(self):
        """Even a loopback→loopback redirect is refused (redirect class, not target)."""
        import urllib.error

        class RedirectHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(301)
                self.send_header("Location", "http://127.0.0.1:1/other")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), RedirectHandler)
        port = server.server_address[1]
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        try:
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                H._post_completion_callback(
                    f"http://127.0.0.1:{port}/cb",
                    None,
                    None,
                    "hook:redir",
                    "completed",
                    "data",
                )
            assert exc_info.value.code == 301
        finally:
            server.server_close()
            thread.join(timeout=5)


# ── Hardening: scheme validation in defense-in-depth helper ──


class TestCallbackSchemeValidation:
    """Defense-in-depth helper must reject https and non-http schemes."""

    def test_rejects_https_loopback(self):
        """https://127.0.0.1 is refused by the helper even though it is loopback."""
        with pytest.raises(ValueError, match="http on loopback"):
            H._post_completion_callback(
                "https://127.0.0.1:8080/cb", None, None, "hook:x", "completed", "r"
            )

    def test_rejects_ftp_loopback(self):
        """ftp://127.0.0.1 is refused."""
        with pytest.raises(ValueError, match="http on loopback"):
            H._post_completion_callback(
                "ftp://127.0.0.1/cb", None, None, "hook:x", "completed", "r"
            )

    def test_rejects_file_scheme(self):
        """file:// is refused."""
        with pytest.raises(ValueError, match="http on loopback"):
            H._post_completion_callback(
                "file:///etc/passwd", None, None, "hook:x", "completed", "r"
            )


# ── Hardening: UTF-8 byte-accurate truncation ──


class TestTruncateUtf8:
    """_truncate_utf8 must produce <=max_bytes of valid UTF-8."""

    def test_ascii_within_limit(self):
        assert H._truncate_utf8("hello", 10) == "hello"

    def test_ascii_at_limit(self):
        assert H._truncate_utf8("hello", 5) == "hello"

    def test_ascii_over_limit(self):
        assert H._truncate_utf8("hello world", 5) == "hello"

    def test_multibyte_clean_boundary(self):
        """Truncation at a codepoint boundary keeps all preceding characters."""
        # '€' is 3 bytes in UTF-8 (E2 82 AC)
        text = "€€€"  # 9 bytes
        result = H._truncate_utf8(text, 6)
        assert result == "€€"
        assert len(result.encode("utf-8")) == 6

    def test_multibyte_mid_codepoint(self):
        """Truncation mid-codepoint drops the partial character."""
        text = "€€€"  # 9 bytes
        result = H._truncate_utf8(text, 7)  # mid-second-€ byte
        assert result == "€€"
        assert len(result.encode("utf-8")) <= 7

    def test_four_byte_emoji_boundary(self):
        """4-byte emoji (U+1F600) is dropped rather than split."""
        text = "ab😀cd"  # 2 + 4 + 2 = 8 bytes
        result = H._truncate_utf8(text, 5)
        # Only 'ab' fits entirely (2 bytes) + 3 of 4 emoji bytes = partial → dropped
        assert result == "ab"
        assert len(result.encode("utf-8")) <= 5

    def test_mixed_content_boundary(self):
        """Mixed ASCII + multibyte truncated at exact byte boundary."""
        text = "a€b"  # 1 + 3 + 1 = 5 bytes
        result = H._truncate_utf8(text, 4)
        assert result == "a€"
        assert len(result.encode("utf-8")) == 4

    def test_result_never_exceeds_limit(self):
        """Generative: result is always <= max_bytes of UTF-8."""
        # CJK (3 bytes each) mixed with ASCII
        text = "日本語abc日本語def" * 10
        for limit in [0, 1, 2, 3, 7, 15, 31, 64, 100]:
            result = H._truncate_utf8(text, limit)
            encoded = result.encode("utf-8")
            assert len(encoded) <= limit, f"limit={limit}, got {len(encoded)} bytes"

    def test_empty_string(self):
        assert H._truncate_utf8("", 10) == ""

    def test_zero_limit(self):
        assert H._truncate_utf8("hello", 0) == ""


class TestCallbackResultTruncationBytes:
    """The completion callback truncates result by UTF-8 bytes, not chars."""

    def test_multibyte_result_truncated_by_bytes(self):
        """Result and wire payload remain bounded for multibyte text."""
        received: list[dict] = []
        wire_payloads: list[bytes] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                wire_payload = self.rfile.read(length)
                wire_payloads.append(wire_payload)
                received.append(json.loads(wire_payload))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        try:
            # '日' is 3 bytes in UTF-8; send enough to exceed the byte limit
            huge = "日" * (H._CALLBACK_RESULT_MAX_BYTES + 1000)
            H._post_completion_callback(
                f"http://127.0.0.1:{port}/cb", None, None, "hook:k", "completed", huge
            )
        finally:
            server.server_close()
            thread.join(timeout=5)

        assert len(received) == 1
        result_text = received[0]["resultText"]
        assert len(result_text.encode("utf-8")) <= H._CALLBACK_RESULT_MAX_BYTES
        # Should be strictly fewer chars than the byte limit since each char is 3 bytes.
        assert len(result_text) < H._CALLBACK_RESULT_MAX_BYTES
        # Non-ASCII text must be emitted as UTF-8, not expanded into JSON \uXXXX
        # escapes that defeat the intended wire-size bound.
        empty_payload = json.dumps(
            {
                "sessionKey": "hook:k",
                "outcome": "completed",
                "resultText": "",
                "callbackContext": None,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        assert len(wire_payloads) == 1
        assert len(wire_payloads[0]) <= len(empty_payload) + H._CALLBACK_RESULT_MAX_BYTES
        assert b"\\u65e5" not in wire_payloads[0]


# ── Hardening: falsy callback-field type validation ──


class TestFalsyCallbackFieldValidation:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "value", "code"),
        [
            ("callbackUrl", 0, "callback_url_not_a_string"),
            ("callbackToken", False, "callback_token_not_a_string"),
            ("callbackContext", [], "callback_context_not_a_string"),
            ("callbackContext", {}, "callback_context_not_a_string"),
        ],
    )
    async def test_rejects_falsy_non_string_fields(self, wired, field, value, code):
        raw, secret, _entry = _enable_webhooks(wired)
        body = {
            "message": "hello",
            "sessionKey": "hook:falsy-field",
            "callbackUrl": "http://127.0.0.1:9999/cb",
            field: value,
        }
        req = _req(
            "POST",
            "/api/hooks/agent",
            body=body,
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        resp = await H.api_hooks_agent(req)
        assert resp.status == 400
        data = await _payload(resp)
        assert data["code"] == code


# ── Hardening: callbackContext validation ──


class TestCallbackContextValidation:
    @pytest.mark.asyncio
    async def test_rejects_non_string_callback_context(self, wired):
        """callbackContext must be string or null; an int returns 400."""
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:ctx-test",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackContext": 42,
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        resp = await H.api_hooks_agent(req)
        assert resp.status == 400
        data = await _payload(resp)
        assert data["code"] == "callback_context_not_a_string"

    @pytest.mark.asyncio
    async def test_rejects_list_callback_context(self, wired):
        """callbackContext=[] is not a string."""
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:ctx-list",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackContext": ["a", "b"],
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        resp = await H.api_hooks_agent(req)
        assert resp.status == 400
        data = await _payload(resp)
        assert data["code"] == "callback_context_not_a_string"

    @pytest.mark.asyncio
    async def test_rejects_dict_callback_context(self, wired):
        """callbackContext={} is not a string."""
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:ctx-dict",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackContext": {"key": "val"},
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        resp = await H.api_hooks_agent(req)
        assert resp.status == 400
        data = await _payload(resp)
        assert data["code"] == "callback_context_not_a_string"

    @pytest.mark.asyncio
    async def test_accepts_null_callback_context(self, wired):
        """callbackContext=null (None) is valid."""
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:ctx-null",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackContext": None,
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        with patch("asyncio.create_task") as mock_ct:
            mock_ct.return_value = MagicMock()
            mock_ct.return_value.add_done_callback = MagicMock()
            resp = await H.api_hooks_agent(req)
        assert resp.status == 200

    @pytest.mark.asyncio
    async def test_accepts_string_callback_context(self, wired):
        """callbackContext="some-string" is valid."""
        raw, secret, _entry = _enable_webhooks(wired)
        req = _req(
            "POST",
            "/api/hooks/agent",
            body={
                "message": "hello",
                "sessionKey": "hook:ctx-str",
                "callbackUrl": "http://127.0.0.1:9999/cb",
                "callbackContext": "valid-context",
            },
            headers={"Authorization": f"Bearer {raw}"},
            sign_with=secret,
        )
        with patch("asyncio.create_task") as mock_ct:
            mock_ct.return_value = MagicMock()
            mock_ct.return_value.add_done_callback = MagicMock()
            resp = await H.api_hooks_agent(req)
        assert resp.status == 200
