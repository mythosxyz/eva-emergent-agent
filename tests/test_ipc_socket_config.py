"""Tests for the [ipc] socket ownership config: socket_group / socket_mode.

Defaults must be byte-for-byte today's behavior: user-private 0600 socket,
no group handling at all. The feature only exists when explicitly configured.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kon import Config
from kon.config import IPCConfig


def test_defaults_preserve_current_behavior():
    cfg = IPCConfig()
    assert cfg.socket_group == ""
    assert cfg.socket_mode == "0600"
    assert cfg.socket_mode_bits == 0o600


def test_defaults_merge_from_default_config_toml():
    # The shipped defaults/config.toml must parse into the same defaults.
    cfg = Config({}).ipc
    assert cfg.socket_group == ""
    assert cfg.socket_mode == "0600"


def test_socket_mode_normalises_octal_variants():
    assert IPCConfig(socket_mode="0660").socket_mode == "0660"
    assert IPCConfig(socket_mode="660").socket_mode == "0660"
    # TOML octal literals (socket_mode = 0o660) arrive as ints whose value
    # already *is* the permission bits.
    assert Config({"ipc": {"socket_mode": 0o660}}).ipc.socket_mode == "0660"
    assert Config({"ipc": {"socket_mode": 0o600}}).ipc.socket_mode_bits == 0o600


def test_socket_mode_rejects_garbage():
    with pytest.raises(ValidationError, match="octal"):
        IPCConfig(socket_mode="rw-rw----")
    with pytest.raises(ValidationError, match="range"):
        IPCConfig(socket_mode="1777")


def test_socket_group_and_mode_thread_through_config():
    cfg = Config({"ipc": {"enabled": True, "socket_group": "agents", "socket_mode": "0660"}})
    assert cfg.ipc.socket_group == "agents"
    assert cfg.ipc.socket_mode == "0660"
    assert cfg.ipc.socket_mode_bits == 0o660
