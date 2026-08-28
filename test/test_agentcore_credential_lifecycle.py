"""Integrated AgentCore credential lifecycle.

Human first turn → injected login Gateway → synthetic turn → immediate
revocation. The ACP child must never keep a human JWT after unbind.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from kiro_crew.config import KiroCrewConfig
from kiro_crew.platform.bootstrap import build_default_context
from kiro_crew.platform.context import reset_context, set_context
from kiro_crew.platform.defaults import DefaultAgentIdentityProvider
from kiro_crew.platform.governance import parse_policy
from kiro_crew.platform.interfaces import InboundToken, SessionPrincipal

_GATEWAY_URL = "https://gateway.example.test/mcp"
_TOKEN = "sltok-lifecycle-must-not-survive-unbind"


class _CompanionIdentity(DefaultAgentIdentityProvider):
    def __init__(self) -> None:
        self._token = InboundToken(
            scheme="bearer",
            token=_TOKEN,
            expires_at=4_000_000_000.0,
            audience="g",
        )

    def enabled(self) -> bool:
        return True

    def gateway_mcp_spec(self) -> dict[str, object] | None:
        return {"url": _GATEWAY_URL}

    def status(self) -> dict[str, object]:
        return {"credentialKind": "user", "vaultedOwnerToken": False}

    async def vend_gateway_inbound_token(self, principal: SessionPrincipal) -> InboundToken | None:
        return self._token


class _Sessions:
    def __init__(self) -> None:
        self.principal: Any = None
        self.removed: list[str] = []

    def set_principal(self, key: str, principal: Any) -> None:
        self.principal = principal

    def get_principal(self, key: str) -> Any:
        return self.principal

    async def remove(self, key: str) -> None:
        self.removed.append(key)

    async def retract_principal_credentials(self, key: str) -> None:
        from kiro_crew.platform.agentcore_gateway import (
            _recycle_live_session,
            clear_inbound_sidecar,
        )

        await _recycle_live_session(self, key, why="unbind")
        clear_inbound_sidecar(key)


def _install_login() -> None:
    base = build_default_context(KiroCrewConfig())
    set_context(
        dataclasses.replace(
            base,
            agent_identity=_CompanionIdentity(),
            governance=parse_policy(
                {
                    "version": 1,
                    "boot": {"fail_closed": True},
                    "capabilities": {"agentcore": {"enabled": True, "posture": "login"}},
                }
            ),
        )
    )


def test_expired_inbound_token_is_absent_before_sidecar_write() -> None:
    from kiro_crew.platform.agentcore_gateway import _live_inbound_token

    expired = InboundToken(scheme="bearer", token=_TOKEN, expires_at=1.0, audience="g")
    assert _live_inbound_token(expired) is None
    assert _live_inbound_token(None) is None
    live = InboundToken(scheme="bearer", token=_TOKEN, expires_at=4_000_000_000.0, audience="g")
    assert _live_inbound_token(live) is live


@pytest.mark.asyncio
async def test_expired_vend_token_writes_oauth_challenge_not_bearer() -> None:
    """An already-expired JWT must not be written; session/new would loop."""
    import json

    from kiro_crew.platform.agentcore_gateway import prepare_session_gateway

    class _Expired(_CompanionIdentity):
        def __init__(self) -> None:
            self._token = InboundToken(
                scheme="bearer",
                token=_TOKEN,
                expires_at=1.0,
                audience="g",
            )

    try:
        _install_login()
        from kiro_crew.platform.context import current_context, set_context

        ctx = current_context()
        set_context(dataclasses.replace(ctx, agent_identity=_Expired()))
        path = await prepare_session_gateway(
            "dashboard:expired",
            surface="dashboard",
            raw_id="alice",
            sessions=_Sessions(),
        )
        assert path is not None
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw.get("oauth_challenge") is True
        assert "headers" not in raw
        assert "expires_at" not in raw
        assert _TOKEN not in path.read_text(encoding="utf-8")
    finally:
        reset_context()


@pytest.mark.asyncio
async def test_human_first_turn_injects_then_synthetic_revokes() -> None:
    from kiro_crew.platform.agent_identity import clear_session_principal
    from kiro_crew.platform.agentcore_gateway import (
        inbound_sidecar_path,
        prepare_session_gateway,
        session_gateway_servers,
    )

    sessions = _Sessions()
    try:
        _install_login()
        # Human first turn: sidecar exists before session/new.
        attached = await prepare_session_gateway(
            "dashboard:1",
            surface="dashboard",
            raw_id="alice",
            sessions=sessions,
        )
        assert attached is not None
        injected = session_gateway_servers("dashboard:1")
        assert injected
        headers = injected[0].get("headers") or []
        bearer = " ".join(str(item.get("value", "")) for item in headers if isinstance(item, dict))
        assert _TOKEN in bearer
        assert inbound_sidecar_path("dashboard:1").exists()

        # Synthetic turn on the same live session: recycle + drop bearer.
        sessions.principal = SessionPrincipal(
            surface="dashboard",
            subject="dashboard+alice",
            session_key="dashboard:1",
            user_jwt=_TOKEN,
        )
        await prepare_session_gateway("dashboard:1", sessions=sessions)
        assert inbound_sidecar_path("dashboard:1").exists() is False
        assert session_gateway_servers("dashboard:1") == []
        assert "dashboard:1" in sessions.removed

        # Explicit unbind retracts again so a leftover child cannot keep JWT.
        await clear_session_principal(sessions, "dashboard:1")
        assert sessions.principal is None
        assert inbound_sidecar_path("dashboard:1").exists() is False
        assert sessions.removed.count("dashboard:1") >= 2
        assert _TOKEN not in str(session_gateway_servers("dashboard:1"))
    finally:
        reset_context()


@pytest.mark.asyncio
async def test_busy_recycle_raises_before_turn_continues() -> None:
    from kiro_crew.platform.agentcore_gateway import (
        GatewayCredentialError,
        prepare_session_gateway,
    )

    class _Busy:
        def is_busy(self, key: str) -> bool:
            return True

        def get_principal(self, key: str) -> object:
            return object()

    try:
        _install_login()
        await prepare_session_gateway(
            "dashboard:1",
            surface="dashboard",
            raw_id="alice",
            sessions=_Sessions(),
        )
        with pytest.raises(GatewayCredentialError):
            await prepare_session_gateway("dashboard:1", sessions=_Busy())
    finally:
        reset_context()


@pytest.mark.asyncio
async def test_gateway_recycle_releases_held_semaphore(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    from kiro_crew.session import SessionManager

    def factory(session_key=None, agent=None, channel_id=None, **kwargs):
        provider = AsyncMock()
        provider.start = AsyncMock()
        provider.shutdown = AsyncMock()
        provider.is_process_alive = lambda: True
        provider.is_alive = lambda: True
        provider.context_usage_pct = lambda: 0.0
        provider.has_active_turn = lambda: False
        return provider

    mgr = SessionManager(KiroCrewConfig(), provider_factory=factory)
    try:
        await mgr.get_or_create("dash:recycle")
        mgr.release("dash:recycle")
        sess = mgr._sessions["dash:recycle"]
        old_sem = sess.semaphore

        recycled = {"n": 0}

        async def _recycle(_sessions, key):
            recycled["n"] += 1
            if recycled["n"] > 1:
                return False
            await mgr.reset(key, skip_if_busy=False)
            return True

        monkeypatch.setattr(
            "kiro_crew.platform.agentcore_gateway.apply_staged_session_gateway",
            _recycle,
        )
        await mgr.get_or_create("dash:recycle")
        assert old_sem.locked() is False
        mgr.release("dash:recycle")
    finally:
        await mgr.close_all()


def _mock_provider_factory():
    from unittest.mock import AsyncMock

    def factory(session_key=None, agent=None, channel_id=None, **kwargs):
        provider = AsyncMock()
        provider.start = AsyncMock()
        provider.shutdown = AsyncMock()
        provider.is_process_alive = lambda: True
        provider.is_alive = lambda: True
        provider.context_usage_pct = lambda: 0.0
        provider.has_active_turn = lambda: False
        provider.cwd = ""
        return provider

    return factory


@pytest.mark.asyncio
async def test_cold_start_applies_gateway_only_after_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two first messages on one new key must not write the sidecar pre-lease."""
    import asyncio

    from kiro_crew.session import SessionManager

    held: list[bool] = []

    async def _apply(sessions, key):
        sess = sessions._sessions.get(key)
        held.append(sess is not None and sess.semaphore.locked())
        return False

    monkeypatch.setattr(
        "kiro_crew.platform.agentcore_gateway.apply_staged_session_gateway",
        _apply,
    )
    mgr = SessionManager(KiroCrewConfig(), provider_factory=_mock_provider_factory())

    async def _claim() -> None:
        await mgr.get_or_create("discord:shared")
        mgr.release("discord:shared")

    try:
        await asyncio.wait_for(asyncio.gather(_claim(), _claim()), timeout=5)
        assert held
        assert all(held)
    finally:
        await mgr.close_all()


@pytest.mark.asyncio
async def test_unstaged_apply_retracts_leftover_bearer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kiro_crew.platform import agentcore_gateway as gw

    recycled: dict[str, object] = {}

    async def _recycle(sessions: Any, key: str, *, why: str, hold_lease: bool = False) -> bool:
        recycled["why"] = why
        recycled["key"] = key
        return True

    monkeypatch.setattr(gw, "_recycle_live_session", _recycle)
    monkeypatch.setattr(gw, "inbound_sidecar_state", lambda key: "present")
    monkeypatch.setattr(
        gw, "clear_inbound_sidecar", lambda key: recycled.setdefault("cleared", True)
    )

    class _Sess:
        def get_principal(self, key: str) -> str:
            return "slack+U1"

    assert await gw.apply_staged_session_gateway(_Sess(), "slack:1") is True
    assert recycled["why"] == "unbound"
    assert recycled["key"] == "slack:1"
    assert recycled["cleared"] is True


@pytest.mark.asyncio
async def test_staged_apply_restages_bind_after_recycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kiro_crew.platform import agentcore_gateway as gw

    gw.stage_session_gateway("dash:1", "dashboard", "alice")

    async def _apply(
        session_key: str,
        *,
        surface: str | None,
        raw_id: str | None,
        sessions: Any,
        hold_lease: bool,
    ) -> bool:
        assert session_key == "dash:1"
        assert surface == "dashboard"
        assert raw_id == "alice"
        return True

    monkeypatch.setattr(gw, "_apply_session_gateway", _apply)
    assert await gw.apply_staged_session_gateway(None, "dash:1") is True
    assert gw.take_staged_gateway("dash:1") == ("dashboard", "alice")


def test_get_or_create_does_not_apply_staged_gateway_before_pool() -> None:
    import inspect

    from kiro_crew.session import SessionManager

    src = inspect.getsource(SessionManager.get_or_create)
    refused = src.index("raise SpeculativeResumeRefused(key)")
    pool = src.index("Try warm pool first")
    assert "await self._apply_staged_gateway(key)" not in src[refused:pool]
    assert "await self._apply_staged_gateway(key)" in src[pool:]
