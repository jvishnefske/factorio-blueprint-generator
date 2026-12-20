"""`live.lan`'s command line: the per-run oracle port concurrent bots need."""

from __future__ import annotations

from live import lan


def test_oracle_port_defaults_to_the_oracles_own(monkeypatch):
    seen = {}
    monkeypatch.setattr(lan, "run", lambda args, observer=None: seen.setdefault("args", args) and 0)
    assert lan.main(["run", "--through", "M1"]) == 0
    assert seen["args"].oracle_port is None


def test_oracle_port_is_taken_from_the_command_line(monkeypatch):
    seen = {}
    monkeypatch.setattr(lan, "run", lambda args, observer=None: seen.setdefault("args", args) and 0)
    assert lan.main(["run", "--oracle-port", "36105", "--port", "36005"]) == 0
    assert (seen["args"].oracle_port, seen["args"].port) == (36105, 36005)


def test_whitelist_cli_flags(monkeypatch):
    seen = {}
    monkeypatch.setattr(lan, "run", lambda args, observer=None: seen.setdefault("args", args) and 0)
    assert lan.main(["run", "--allow-player", "alice", "--allow-player", "bob"]) == 0
    assert seen["args"].allow_player == ["alice", "bob"]
    assert seen["args"].no_whitelist is False

    seen.clear()
    assert lan.main(["run", "--no-whitelist"]) == 0
    assert seen["args"].no_whitelist is True
