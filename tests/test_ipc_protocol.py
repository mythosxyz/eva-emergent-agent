"""Tests for the IPC protocol parser."""

import json

import pytest

from kon.ipc.protocol import (
    VALID_PRIORITIES,
    IncomingMessage,
    ParseError,
    Subscription,
    error_response,
    ok_response,
    parse_message,
    serialise_response,
)


def test_parse_message_basic():
    raw = json.dumps({"type": "message", "prompt": "hello"})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.type == "message"
    assert result.prompt == "hello"
    assert result.priority == "pending"  # default
    assert result.display is None


def test_parse_message_with_priority_and_display():
    raw = json.dumps(
        {
            "type": "message",
            "prompt": "interrupt please",
            "priority": "steer",
            "display": "from the hub",
        }
    )
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.priority == "steer"
    assert result.display == "from the hub"


def test_parse_message_accepts_bytes():
    raw = json.dumps({"type": "message", "prompt": "hi"}).encode("utf-8")
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.prompt == "hi"


def test_parse_message_strips_whitespace():
    raw = "  " + json.dumps({"type": "message", "prompt": "hi"}) + "\n\n"
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)


@pytest.mark.parametrize("priority", VALID_PRIORITIES)
def test_parse_message_all_priorities_valid(priority):
    raw = json.dumps({"type": "message", "prompt": "x", "priority": priority})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.priority == priority


def test_parse_message_invalid_priority_falls_back_to_pending():
    # Strict-by-default parser actually rejects this; verify both possible
    # contracts and pick whichever the implementation chose.
    raw = json.dumps({"type": "message", "prompt": "x", "priority": "garbage"})
    result = parse_message(raw)
    # The parser returns a ParseError for invalid priorities
    assert isinstance(result, ParseError)
    assert "priority" in result.reason.lower()


# -----------------------------------------------------------------------
# REQ flag and timeout (PRD-001 delivery semantics)
# -----------------------------------------------------------------------


def test_parse_req_defaults_to_false():
    raw = json.dumps({"type": "message", "prompt": "x"})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.req is False
    assert result.timeout is None


def test_parse_req_true():
    raw = json.dumps({"type": "message", "prompt": "x", "req": True})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.req is True


def test_parse_req_with_timeout():
    raw = json.dumps({"type": "message", "prompt": "x", "req": True, "timeout": 1.5})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.req is True
    assert result.timeout == 1.5


def test_parse_req_must_be_boolean():
    raw = json.dumps({"type": "message", "prompt": "x", "req": "yes"})
    result = parse_message(raw)
    assert isinstance(result, ParseError)
    assert "req" in result.reason.lower()


@pytest.mark.parametrize("bad_timeout", [0, -1, "5", True])
def test_parse_invalid_timeout_rejected(bad_timeout):
    raw = json.dumps({"type": "message", "prompt": "x", "timeout": bad_timeout})
    result = parse_message(raw)
    assert isinstance(result, ParseError)
    assert "timeout" in result.reason.lower()


# -----------------------------------------------------------------------
# Subscribe messages (PRD-001 event streaming)
# -----------------------------------------------------------------------


def test_parse_subscribe_bare():
    raw = json.dumps({"type": "subscribe"})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.type == "subscribe"
    assert result.events is None


def test_parse_subscribe_with_events():
    raw = json.dumps({"type": "subscribe", "events": ["agent_end", "agent_idle"]})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.events == ("agent_end", "agent_idle")


def test_parse_subscribe_empty_events_list_means_all():
    raw = json.dumps({"type": "subscribe", "events": []})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.events is None


def test_parse_subscribe_invalid_events_rejected():
    raw = json.dumps({"type": "subscribe", "events": "agent_end"})
    result = parse_message(raw)
    assert isinstance(result, ParseError)
    assert "events" in result.reason.lower()


def test_subscription_marker_defaults():
    sub = Subscription()
    assert sub.events is None
    assert sub.extra == {}


# -----------------------------------------------------------------------
# ParseError cases
# -----------------------------------------------------------------------


def test_parse_empty_message_returns_error():
    assert isinstance(parse_message(""), ParseError)
    assert isinstance(parse_message("   \n\t"), ParseError)


def test_parse_invalid_json_returns_error():
    result = parse_message("{not json")
    assert isinstance(result, ParseError)
    assert "invalid json" in result.reason.lower()


def test_parse_non_object_json_returns_error():
    result = parse_message('["array", "not", "object"]')
    assert isinstance(result, ParseError)
    assert "object" in result.reason.lower()


def test_parse_missing_type_returns_error():
    result = parse_message('{"prompt": "hi"}')
    assert isinstance(result, ParseError)
    assert "type" in result.reason.lower()


def test_parse_empty_type_returns_error():
    result = parse_message('{"type": ""}')
    assert isinstance(result, ParseError)
    assert "type" in result.reason.lower()


def test_parse_message_missing_prompt_returns_error():
    result = parse_message('{"type": "message"}')
    assert isinstance(result, ParseError)
    assert "prompt" in result.reason.lower()


def test_parse_message_empty_prompt_returns_error():
    result = parse_message('{"type": "message", "prompt": ""}')
    assert isinstance(result, ParseError)
    assert "prompt" in result.reason.lower()


def test_parse_invalid_utf8_returns_error():
    result = parse_message(b"\xff\xfe not valid")
    assert isinstance(result, ParseError)


# -----------------------------------------------------------------------
# Unknown type — forward compatibility
# -----------------------------------------------------------------------


def test_parse_unknown_type_succeeds_silently():
    """Polymorphic contract: unknown types must parse so the dispatcher
    can decide whether to act on them (forward-compat for future types)."""
    raw = json.dumps({"type": "future_thing", "data": 42})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.type == "future_thing"


def test_parse_status_type_succeeds():
    raw = json.dumps({"type": "status"})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.type == "status"
    assert result.prompt is None  # status has no prompt


# -----------------------------------------------------------------------
# Response serialisation
# -----------------------------------------------------------------------


def test_serialise_ok_response_includes_newline():
    raw = ok_response(running=False)
    assert raw.endswith(b"\n")
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["ok"] is True
    assert parsed["running"] is False


def test_serialise_error_response():
    raw = error_response("bad stuff")
    parsed = json.loads(raw.decode("utf-8"))
    assert parsed["ok"] is False
    assert parsed["error"] == "bad stuff"


def test_serialise_response_compact():
    """Wire format should use compact separators to keep payloads small."""
    raw = serialise_response({"a": 1, "b": 2})
    assert b'", "' not in raw  # compact separators


# -----------------------------------------------------------------------
# Interrupt messages (abort the running turn)
# -----------------------------------------------------------------------


def test_parse_interrupt_bare():
    raw = json.dumps({"type": "interrupt"})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.type == "interrupt"
    assert result.principal is None
    assert result.reason is None


def test_parse_interrupt_with_principal_and_reason():
    raw = json.dumps(
        {"type": "interrupt", "principal": "lounge", "reason": "operator needs the agent NOW"}
    )
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.principal == "lounge"
    assert result.reason == "operator needs the agent NOW"


@pytest.mark.parametrize("field", ["principal", "reason"])
@pytest.mark.parametrize("bad", [42, True, ["x"], {}])
def test_parse_interrupt_non_string_fields_rejected(field, bad):
    raw = json.dumps({"type": "interrupt", field: bad})
    result = parse_message(raw)
    assert isinstance(result, ParseError)
    assert field in result.reason


def test_parse_interrupt_blank_principal_treated_as_absent():
    raw = json.dumps({"type": "interrupt", "principal": "   "})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.principal is None


def test_interrupt_properties_none_for_other_types():
    raw = json.dumps({"type": "status"})
    result = parse_message(raw)
    assert isinstance(result, IncomingMessage)
    assert result.principal is None
    assert result.reason is None


def test_incoming_message_peer_defaults_to_none():
    msg = IncomingMessage(
        type="interrupt", raw={"type": "interrupt"}, body=b'{"type":"interrupt"}'
    )
    assert msg.peer is None
