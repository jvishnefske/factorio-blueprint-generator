"""Offline tests of live/netresearch.py (the oracle run itself is -m game)."""

from __future__ import annotations

import os
import zipfile

import pytest

from live import netresearch as NR
from live import oracle


def make_zip(path, valid=True, mtime=None):
    if valid:
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("level.dat", b"x")
    else:
        path.write_bytes(b"PK\x03\x04 half a zip")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


DUMP = {
    "researched": ["automation", "logistics"],
    "current": "steel-processing",
    "queue": ["steel-processing", "electronics"],
    "production": {"iron-plate": 10.0},
    "rockets_launched": 0,
    "ticks": 3600,
}


@pytest.fixture
def saves(tmp_path):
    d = tmp_path / "srv" / "saves"
    d.mkdir(parents=True)
    return d


def test_zip_complete(tmp_path):
    assert NR.zip_complete(make_zip(tmp_path / "a.zip"))
    assert not NR.zip_complete(make_zip(tmp_path / "b.zip", valid=False))
    assert not NR.zip_complete(tmp_path / "missing.zip")
    with zipfile.ZipFile(tmp_path / "empty.zip", "w"):
        pass
    assert not NR.zip_complete(tmp_path / "empty.zip")


def test_newest_autosave_skips_incomplete_files(saves):
    now = 1_000_000.0
    make_zip(saves / "server.zip", mtime=now - 500)  # not an autosave
    old = make_zip(saves / "_autosave1.zip", mtime=now - 120)
    assert NR.newest_autosave(saves, now=lambda: now) == old
    # the slot is being rewritten: a half-written newer file is skipped ...
    torn = make_zip(saves / "_autosave2.zip", valid=False, mtime=now - 30)
    assert NR.newest_autosave(saves, now=lambda: now) == old
    # ... so is the game's in-flight name, and a file touched a moment ago
    make_zip(saves / "_autosave3.tmp.zip", mtime=now - 30)
    fresh = make_zip(saves / "_autosave4.zip", mtime=now - 0.2)
    assert NR.newest_autosave(saves, settle=1.0, now=lambda: now) == old
    # once settled and whole, the newest wins
    torn.unlink()
    assert NR.newest_autosave(saves, settle=0.1, now=lambda: now) == fresh


def test_newest_autosave_none_without_saves(saves):
    assert NR.newest_autosave(saves) is None
    assert NR.newest_autosave(saves.parent / "nowhere") is None


def make_research(tmp_path, saves, dump, **kw):
    return NR.NetResearch(saves.parent, scratch=tmp_path / "scratch", dump=dump, settle=0.0, **kw)


def test_reads_research_from_the_newest_autosave(tmp_path, saves):
    seen = []

    def dump(save):
        seen.append(save.name)
        return DUMP

    r = make_research(tmp_path, saves, dump)
    assert r() is None and r.progress is None  # no autosave yet
    save = make_zip(saves / "_autosave1.zip", mtime=1_700_000_000)
    got = r()
    assert got == (frozenset({"automation", "logistics"}), "steel-processing")
    assert r.progress is DUMP and r.progress["queue"][0] == "steel-processing"
    assert r.progress_time == save.stat().st_mtime == 1_700_000_000
    assert seen == ["_autosave1.zip"]


def test_rate_limit_and_unchanged_saves_do_not_redump(tmp_path, saves):
    calls = []
    r = make_research(tmp_path, saves, lambda s: calls.append(s) or DUMP, min_interval=3600.0)
    make_zip(saves / "_autosave1.zip", mtime=1_700_000_000)
    assert r() is not None and len(calls) == 1
    make_zip(saves / "_autosave1.zip", mtime=1_700_000_100)  # the game rewrote the slot
    assert r() is not None and len(calls) == 1  # rate limited
    r.refresh()  # refresh ignores the rate limit
    assert len(calls) == 2 and r.progress_time == 1_700_000_100
    r.refresh()  # nothing newer to learn from
    assert len(calls) == 2


def test_a_failing_oracle_keeps_the_last_state_and_logs(tmp_path, saves):
    logs = []
    state = {"fail": False}

    def dump(save):
        if state["fail"]:
            raise RuntimeError("oracle server did not start")
        return DUMP

    r = make_research(tmp_path, saves, dump, log=logs.append, min_interval=0.0)
    make_zip(saves / "_autosave1.zip", mtime=1_700_000_000)
    first = r()
    state["fail"] = True
    make_zip(saves / "_autosave1.zip", mtime=1_700_000_100)
    assert r() == first
    assert "oracle server did not start" in logs[0]
    assert r.progress_time == 1_700_000_000  # still the save we actually read


def test_empty_research_normalizes(tmp_path, saves):
    r = make_research(tmp_path, saves, lambda s: {"researched": [], "current": None})
    make_zip(saves / "_autosave1.zip")
    assert r() == (frozenset(), None)


def test_a_save_replaced_between_listing_and_stat_is_ignored(tmp_path, saves, monkeypatch):
    r = make_research(tmp_path, saves, lambda s: DUMP)
    ghost = saves / "_autosave1.zip"  # never created: stat() raises
    monkeypatch.setattr(r, "newest_autosave", lambda: ghost)
    assert r() is None


def test_oracle_dump_uses_the_given_port_and_removes_its_copy(tmp_path, saves, monkeypatch):
    seen = {}

    def fake_dump_progress(save, workdir):
        seen["port"] = oracle.PORT
        seen["workdir"] = workdir
        copy = workdir / "saves" / "oracle-copy.zip"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(b"copy of the save")
        return DUMP

    monkeypatch.setattr(oracle, "dump_progress", fake_dump_progress)
    before = oracle.PORT
    r = NR.NetResearch(saves.parent, scratch=tmp_path / "scratch", port=34322, settle=0.0)
    save = make_zip(saves / "_autosave1.zip")
    assert r._oracle_dump(save) == DUMP
    assert seen == {"port": 34322, "workdir": tmp_path / "scratch"}
    assert before == oracle.PORT  # restored
    assert not (tmp_path / "scratch" / "saves" / "oracle-copy.zip").exists()


def test_oracle_dump_default_port_and_cleanup_on_failure(tmp_path, saves, monkeypatch):
    def boom(save, workdir):
        copy = workdir / "saves" / "oracle-copy.zip"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(b"x")
        assert before == oracle.PORT
        raise RuntimeError("no result")

    before = oracle.PORT
    monkeypatch.setattr(oracle, "dump_progress", boom)
    r = NR.NetResearch(saves.parent, settle=0.0)
    assert r.scratch == saves.parent / "oracle-progress"
    with pytest.raises(RuntimeError):
        r._oracle_dump(make_zip(saves / "_autosave1.zip"))
    assert not (r.scratch / "saves" / "oracle-copy.zip").exists()
    assert before == oracle.PORT


def test_newest_autosave_method_uses_the_servers_saves_dir(tmp_path, saves):
    r = make_research(tmp_path, saves, lambda s: DUMP)
    assert r.newest_autosave() is None
    save = make_zip(saves / "_autosave1.zip", mtime=1_700_000_000)
    assert r.newest_autosave() == save
