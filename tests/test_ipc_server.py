"""Integration tests for the IPC server: real Unix socket, real asyncio loops.

These exercise the end-to-end path: start IPCServer → connect with the client
function → assert handler was invoked and response round-trips. Bidirectional
subscriptions (PRD-001) are covered here too: real sockets, real event pushes.
"""

from __future__ import annotations

import asyncio
import grp
import json
import os

import pytest
import pytest_asyncio

from kon.ipc.client import build_send_payload, send_message, send_status, subscribe_stream
from kon.ipc.protocol import IncomingMessage, Subscription
from kon.ipc.server import IPCServer, discover_socket, get_socket_path

pytestmark = pytest.mark.asyncio


async def _handler(msg: IncomingMessage) -> dict:
    if msg.type == "status":
        return {"running": False, "queue": 0, "later": 0}
    return {}


async def _subscribing_handler(msg: IncomingMessage) -> dict | Subscription:
    if msg.type == "subscribe":
        return Subscription(events=frozenset(msg.events) if msg.events else None)
    return await _handler(msg)


@pytest_asyncio.fixture
async def ipc_server(tmp_path, monkeypatch):
    """Start a real IPCServer on a tmpdir socket."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    socket_path = get_socket_path()
    server = IPCServer(_handler, socket_path)
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


async def test_server_starts_and_creates_socket(ipc_server, tmp_path):
    """The socket file exists and is a socket."""
    socket_path = get_socket_path()
    assert socket_path.exists()
    assert socket_path.is_socket()


async def test_server_removes_socket_on_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    socket_path = get_socket_path()
    server = IPCServer(_handler, socket_path)
    await server.start()
    assert socket_path.exists()
    await server.stop()
    assert not socket_path.exists()


async def test_send_message_round_trip(ipc_server):
    """Send a message via client.send_message and receive an ok response."""
    payload = build_send_payload(prompt="hello world", priority="pending")
    response = await send_message(get_socket_path(), payload)
    assert response["ok"] is True


async def test_send_status_returns_running_state(ipc_server):
    response = await send_status(get_socket_path())
    assert response["ok"] is True
    assert response["running"] is False


async def test_handler_invocation_with_parsed_message(tmp_path, monkeypatch):
    """Verify the handler receives a fully-parsed IncomingMessage."""
    received: list[IncomingMessage] = []

    async def capturing_handler(msg: IncomingMessage) -> dict:
        received.append(msg)
        return {}

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    server = IPCServer(capturing_handler, get_socket_path())
    await server.start()
    try:
        payload = build_send_payload(prompt="captured!", priority="steer")
        await send_message(get_socket_path(), payload)
    finally:
        await server.stop()

    assert len(received) == 1
    assert received[0].type == "message"
    assert received[0].prompt == "captured!"
    assert received[0].priority == "steer"


async def test_invalid_json_returns_error_response(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    server = IPCServer(_handler, get_socket_path())
    await server.start()
    try:
        reader, writer = await asyncio.open_unix_connection(str(get_socket_path()))
        writer.write(b"not valid json\n")
        await writer.drain()
        response_line = await asyncio.wait_for(reader.readline(), timeout=2.0)
        writer.close()
        await writer.wait_closed()

        response = json.loads(response_line.decode("utf-8"))
        assert response["ok"] is False
        assert "invalid json" in response["error"].lower()
    finally:
        await server.stop()


async def test_missing_type_returns_error_response(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    server = IPCServer(_handler, get_socket_path())
    await server.start()
    try:
        reader, writer = await asyncio.open_unix_connection(str(get_socket_path()))
        writer.write(b'{"prompt":"hi"}\n')
        await writer.drain()
        response_line = await asyncio.wait_for(reader.readline(), timeout=2.0)
        writer.close()
        await writer.wait_closed()

        response = json.loads(response_line.decode("utf-8"))
        assert response["ok"] is False
        assert "type" in response["error"].lower()
    finally:
        await server.stop()


async def test_socket_mode_is_user_read_write_only(ipc_server):
    """Default socket permissions are 0600 (owner only)."""

    socket_path = get_socket_path()
    mode = socket_path.stat().st_mode & 0o777
    assert mode == 0o600


# -----------------------------------------------------------------------
# Socket ownership: ipc.socket_group / ipc.socket_mode
# -----------------------------------------------------------------------


def _find_member_group() -> str:
    """Name of a group the current user belongs to (chown to it is permitted)."""
    gids = os.getgroups() or [os.getgid()]
    for gid in gids:
        try:
            return grp.getgrgid(gid).gr_name
        except KeyError:
            continue
    return grp.getgrgid(os.getgid()).gr_name


async def test_socket_mode_explicit_applied(tmp_path, monkeypatch):
    """A non-default mode threads through to the socket file."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    socket_path = get_socket_path()
    server = IPCServer(_handler, socket_path, mode=0o640)
    await server.start()
    try:
        assert socket_path.stat().st_mode & 0o777 == 0o640
    finally:
        await server.stop()


async def test_socket_group_sets_group_and_0660(tmp_path, monkeypatch):
    """A configured group chgrps the socket and widens it to 0660."""
    group = _find_member_group()
    gid = grp.getgrnam(group).gr_gid
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    socket_path = get_socket_path()
    server = IPCServer(_handler, socket_path, group=group)
    await server.start()
    try:
        st = socket_path.stat()
        assert st.st_gid == gid
        assert st.st_mode & 0o777 == 0o660
    finally:
        await server.stop()


async def test_socket_group_missing_falls_back_to_user_private(tmp_path, monkeypatch, capsys):
    """An unknown group warns and keeps the user-private 0600 socket."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    socket_path = get_socket_path()
    server = IPCServer(_handler, socket_path, group="eva-no-such-group-xyz")
    await server.start()
    try:
        assert socket_path.exists()  # start() survived the bad group
        assert socket_path.stat().st_mode & 0o777 == 0o600
    finally:
        await server.stop()

    err = capsys.readouterr().err
    assert "eva-no-such-group-xyz" in err
    assert "user-private" in err


async def test_socket_group_chown_failure_falls_back_to_user_private(
    tmp_path, monkeypatch, capsys
):
    """A failing chown (e.g. not a group member) warns and keeps 0600."""
    group = _find_member_group()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    def _fail_chown(path, uid, gid):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "chown", _fail_chown)
    socket_path = get_socket_path()
    server = IPCServer(_handler, socket_path, group=group)
    await server.start()
    try:
        assert socket_path.stat().st_mode & 0o777 == 0o600
    finally:
        await server.stop()

    err = capsys.readouterr().err
    assert group in err
    assert "user-private" in err


async def test_socket_group_round_trip_send(tmp_path, monkeypatch):
    """The widened socket still serves ordinary traffic end to end."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    socket_path = get_socket_path()
    server = IPCServer(_handler, socket_path, group=_find_member_group())
    await server.start()
    try:
        payload = build_send_payload(prompt="group hello", priority="pending")
        response = await send_message(socket_path, payload)
        assert response["ok"] is True
    finally:
        await server.stop()


async def test_discover_socket_finds_live_socket(ipc_server):
    found = discover_socket()
    assert found is not None
    assert found == get_socket_path()


async def test_discover_socket_returns_none_when_no_socket(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    found = discover_socket()
    assert found is None


# -----------------------------------------------------------------------
# Bidirectional subscriptions (PRD-001)
# -----------------------------------------------------------------------


async def _connect_raw(socket_path):
    return await asyncio.open_unix_connection(str(socket_path))


async def _read_line(reader, timeout=2.0) -> dict:
    line = await asyncio.wait_for(reader.readline(), timeout=timeout)
    return json.loads(line.decode("utf-8"))


async def test_subscribe_receives_published_events(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    socket_path = get_socket_path()
    server = IPCServer(_subscribing_handler, socket_path)
    await server.start()
    try:
        reader, writer = await _connect_raw(socket_path)
        writer.write(b'{"type": "subscribe"}\n')
        await writer.drain()

        ack = await _read_line(reader)
        assert ack["ok"] is True
        assert ack["subscribed"] is True
        assert server.subscriber_count == 1

        delivered = server.publish("agent_idle", {"cwd": "/tmp/x"})
        assert delivered == 1

        event = await _read_line(reader)
        assert event == {"type": "event", "event": "agent_idle", "cwd": "/tmp/x"}
        writer.close()
        await writer.wait_closed()
    finally:
        await server.stop()


async def test_subscribe_filter_excludes_unmatched_events(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    socket_path = get_socket_path()

    server = IPCServer(_subscribing_handler, socket_path)
    await server.start()
    try:
        reader, writer = await _connect_raw(socket_path)
        writer.write(b'{"type": "subscribe", "events": ["agent_end"]}\n')
        await writer.drain()
        ack = await _read_line(reader)
        assert ack["ok"] is True
        assert ack["events"] == ["agent_end"]  # filter echoed back, sorted

        delivered = server.publish("text_delta", {"delta": "hi"})
        assert delivered == 0  # filtered out
        delivered = server.publish("agent_end", {"stop_reason": "stop"})
        assert delivered == 1

        event = await _read_line(reader)
        assert event["event"] == "agent_end"
        assert event["stop_reason"] == "stop"
        writer.close()
        await writer.wait_closed()
    finally:
        await server.stop()


async def test_publish_with_no_subscribers_is_noop(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    server = IPCServer(_handler, get_socket_path())
    await server.start()
    try:
        assert server.publish("agent_idle") == 0
    finally:
        await server.stop()


async def test_subscriber_disconnect_prunes_registry(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    server = IPCServer(_subscribing_handler, get_socket_path())
    await server.start()
    try:
        reader, writer = await _connect_raw(get_socket_path())
        writer.write(b'{"type": "subscribe"}\n')
        await writer.drain()
        await _read_line(reader)
        assert server.subscriber_count == 1

        writer.close()
        await writer.wait_closed()
        # The server's read loop notices EOF and deregisters the subscriber.
        for _ in range(50):
            if server.subscriber_count == 0:
                break
            await asyncio.sleep(0.02)
        assert server.subscriber_count == 0
        assert server.publish("agent_idle") == 0
    finally:
        await server.stop()


async def test_max_subscribers_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    server = IPCServer(_subscribing_handler, get_socket_path(), max_subscribers=1)
    await server.start()
    try:
        r1, w1 = await _connect_raw(get_socket_path())
        w1.write(b'{"type": "subscribe"}\n')
        await w1.drain()
        ack1 = await _read_line(r1)
        assert ack1["subscribed"] is True

        r2, w2 = await _connect_raw(get_socket_path())
        w2.write(b'{"type": "subscribe"}\n')
        await w2.drain()
        ack2 = await _read_line(r2)
        assert ack2["ok"] is False
        assert "limit" in ack2["error"]

        w1.close()
        w2.close()
        await w1.wait_closed()
        await w2.wait_closed()
    finally:
        await server.stop()


async def test_stop_closes_subscriber_connections(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    socket_path = get_socket_path()
    server = IPCServer(_subscribing_handler, socket_path)
    await server.start()
    reader, writer = await _connect_raw(socket_path)
    writer.write(b'{"type": "subscribe"}\n')
    await writer.drain()
    await _read_line(reader)

    await server.stop()

    # Server-side stop closes the stream: EOF for the client.
    line = await asyncio.wait_for(reader.readline(), timeout=2.0)
    assert line == b""
    writer.close()


async def test_handler_ipc_client_error_maps_to_clean_error(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    async def rejecting_handler(msg: IncomingMessage) -> dict:
        from kon.ipc.protocol import IPCClientError

        raise IPCClientError("event streaming disabled by config (ipc.events = false)")

    server = IPCServer(rejecting_handler, get_socket_path())
    await server.start()
    try:
        reader, writer = await _connect_raw(get_socket_path())
        writer.write(b'{"type": "subscribe"}\n')
        await writer.drain()
        response = await _read_line(reader)
        assert response["ok"] is False
        assert "disabled" in response["error"]
        assert "handler error" not in response["error"]
        writer.close()
        await writer.wait_closed()
    finally:
        await server.stop()


async def test_client_subscribe_stream_round_trip(tmp_path, monkeypatch):
    """End-to-end with the real client helper: subscribe → publish → callback."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    received: list[dict] = []

    server = IPCServer(_subscribing_handler, get_socket_path())
    await server.start()

    stream_task = asyncio.create_task(
        subscribe_stream(get_socket_path(), None, on_event=received.append)
    )
    # Wait for the subscription to register, then push events.
    for _ in range(50):
        if server.subscriber_count == 1:
            break
        await asyncio.sleep(0.02)
    assert server.subscriber_count == 1

    server.publish("agent_start")
    server.publish("turn_end", {"turn": 1, "text": "done"})

    # Ending the stream (server stop → EOF) makes subscribe_stream return.
    await server.stop()
    ack = await asyncio.wait_for(stream_task, timeout=2.0)

    assert ack["ok"] is True
    assert ack["subscribed"] is True
    assert [e["event"] for e in received] == ["agent_start", "turn_end"]
    assert received[1]["text"] == "done"


async def test_req_message_round_trip(tmp_path, monkeypatch):
    """A req-flagged message parses and round-trips through the server."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    server = IPCServer(_handler, get_socket_path())
    await server.start()
    try:
        payload = build_send_payload(
            prompt="must arrive", priority="pending", req=True, timeout=1.5
        )
        assert payload["req"] is True
        assert payload["timeout"] == 1.5
        response = await send_message(get_socket_path(), payload, timeout=5.0)
        assert response["ok"] is True
    finally:
        await server.stop()


# -----------------------------------------------------------------------
# Peer identity (SO_PEERCRED) and interrupt round-trip
# -----------------------------------------------------------------------


async def test_handler_receives_peer_identity(tmp_path, monkeypatch):
    """The server attaches the connecting process's kernel credentials."""
    import pwd

    received: list[IncomingMessage] = []

    async def capturing_handler(msg: IncomingMessage) -> dict:
        received.append(msg)
        return {}

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    server = IPCServer(capturing_handler, get_socket_path())
    await server.start()
    try:
        await send_message(get_socket_path(), {"type": "status"})
    finally:
        await server.stop()

    assert len(received) == 1
    peer = received[0].peer
    if peer is not None:  # SO_PEERCRED unavailable on this platform
        user = pwd.getpwuid(os.getuid()).pw_name
        assert user in peer
        assert f"pid {os.getpid()}" in peer


async def test_interrupt_round_trip_over_real_socket(tmp_path, monkeypatch):
    """`{"type": "interrupt"}` parses, reaches the handler, and answers ok."""
    from kon.ipc.client import send_interrupt

    handled: list[IncomingMessage] = []

    async def interrupt_handler(msg: IncomingMessage) -> dict:
        handled.append(msg)
        return {"interrupted": True, "principal": msg.principal}

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    server = IPCServer(interrupt_handler, get_socket_path())
    await server.start()
    try:
        response = await send_interrupt(get_socket_path(), "watchdog", "stream stalled too long")
    finally:
        await server.stop()

    assert response["ok"] is True
    assert response["interrupted"] is True
    assert response["principal"] == "watchdog"
    assert handled[0].type == "interrupt"
    assert handled[0].reason == "stream stalled too long"
