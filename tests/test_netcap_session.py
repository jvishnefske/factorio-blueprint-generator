"""Offline checks for the real-session capture utility."""

import configparser
import json
import subprocess

import pytest

from tools import netcap_session


def test_client_config_creates_isolated_client_settings(tmp_path):
    workdir = tmp_path / "client"
    config = configparser.ConfigParser()
    config.read(netcap_session.client_config(workdir))
    assert config["path"]["write-data"] == str(workdir)
    assert config["path"]["read-data"] == str(netcap_session.oracle.FACTORIO_DATA)
    assert config["graphics"]["full-screen"] == "false"
    assert config["sound"]["master-volume"] == "0.0"
    player = json.loads((workdir / "player-data.json").read_text())
    assert player == {"service-username": "protobot", "latest-multiplayer-connections": []}


def test_session_marks_persist_ordered_events_and_isolates_display(tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":900")
    session = netcap_session.Session(tmp_path, ":71")
    session.mark("start", port=123)
    session.mark("stop")
    events = json.loads((tmp_path / "events.json").read_text())
    assert [e["what"] for e in events] == ["start", "stop"]
    assert events[0]["port"] == 123
    assert all(isinstance(e["t"], float) for e in events)
    assert session.env()["DISPLAY"] == ":71"
    assert netcap_session.os.environ["DISPLAY"] == ":900"


def test_wait_log_matches_and_stops_when_process_exits(tmp_path):
    path = tmp_path / "game.log"
    path.write_bytes(b"invalid utf8 \xff to(InGame)")
    assert netcap_session.wait_log(path, "to(InGame)", 1)
    process = subprocess.Popen(["true"])
    process.wait(timeout=5)
    assert not netcap_session.wait_log(path, "not present", 1, process)
    assert not netcap_session.wait_log(tmp_path / "absent", "anything", 0)


@pytest.mark.parametrize("display", [":71;touch /tmp/pwn", "--help", "localhost:71"])
def test_main_rejects_invalid_display_before_starting_server(tmp_path, monkeypatch, display):
    monkeypatch.setattr(netcap_session, "default_root", lambda: pytest.fail("must validate first"))
    with pytest.raises((ValueError, SystemExit)):
        netcap_session.main(["--display", display, "--out", str(tmp_path / "capture")])
    assert not (tmp_path / "capture").exists()
