"""The trace format: writer/reader round trip, validation, scrubbing."""

from __future__ import annotations

import json
import lzma
import os

import numpy as np
import pytest

from az.traces import format as fmt


def header(**over) -> dict:
    h = {
        "trace_id": "t1",
        "seed": 7,
        "map_gen": {"seed": 7},
        "game": {"version": "2.0.77"},
        "pristine": True,
        "speed": 1.0,
        "plan": {"id": "p", "kind": "compiler", "n_steps": 2},
        "code": {"git_sha": "abc"},
        "host": {"loadavg": [0.1]},
        "recorder": {"name": "test"},
    }
    h.update(over)
    return h


def step(name: str, **over) -> dict:
    s = {
        "step": name,
        "kind": "walk",
        "params": {"x": 1.0},
        "milestone": "M1",
        "status": "verified",
        "outcome": "accepted",
        "attempts": 1,
        "wall_s": 1.5,
        "tick0": 10,
        "tick1": 70,
        "snap_before": 0,
        "snap_after": 1,
    }
    s.update(over)
    return s


def write_trace(path, *, macro=False, close=True) -> fmt.TraceWriter:
    w = fmt.TraceWriter(path, header())
    w.add_snapshot({"tick": 10, "inventory": {"wood": 1}, "entities": []})
    w.add_snapshot({"tick": 70, "inventory": {"wood": 5}, "entities": [{"name": "boiler"}]})
    w.add_step(step("s1"))
    w.add_step(step("s2", snap_before=1, snap_after=1, outcome="recovered", attempts=2))
    w.add_event(70, "milestone", {"name": "M1"})
    for t in range(10, 20):
        w.crc(t, 1000 + t)
    w.crc(15, 5)  # a tick seen again is ignored
    w.pos(10, 1.0, 2.0)
    w.pos(16, 1.5, 2.5)
    w.add_echo(12, 1, "StartWalking", [0.5, 0.25])
    if macro:
        for j in range(3):
            w.macro_step(
                {
                    "features": np.full(172, j, dtype=np.float32),
                    "mask": np.ones(108, dtype=bool),
                    "action": j,
                    "label": f"a{j}",
                    "t0": float(j),
                    "t1": j + 1.0,
                    "ok": True,
                }
            )
    if close:
        w.close({"outcome": "complete", "milestone_ticks": {"M1": 70}})
    return w


def test_round_trip(tmp_path):
    write_trace(tmp_path / "t")
    t = fmt.Trace.open(tmp_path / "t")
    assert t.id == "t1"
    assert t.seed == 7
    assert t.plan_kind == "compiler"
    assert [s["step"] for s in t.steps] == ["s1", "s2"]
    assert [s["i"] for s in t.steps] == [0, 1]
    assert [k["tick"] for k in t.snapshots] == [10, 70]
    assert t.snapshot_for(t.steps[0], after=True)["inventory"] == {"wood": 5}
    assert t.snapshot_for({"snap_before": None}) is None
    assert t.events[0]["type"] == "milestone"
    assert t.echo == [[12, 1, "StartWalking", [0.5, 0.25]]]
    assert t.final["outcome"] == "complete"
    assert t.milestones == {"M1": 70}
    assert t.closed
    ticks = t.ticks
    assert ticks["crc_tick"].tolist() == list(range(10, 20))
    assert ticks["crc"][5] == 1015  # the repeated tick 15 did not overwrite it
    assert ticks["pos_x"].tolist() == [1.0, 1.5]
    assert t.macro is None
    assert t.size_bytes() > 0
    assert fmt.validate(tmp_path / "t") == []


def test_a_second_writer_on_an_interrupted_trace_starts_over(tmp_path):
    d = tmp_path / "t"
    write_trace(d, close=False)  # the first attempt died: two steps, no final.json
    first = fmt.Trace.open(d)
    assert [s["i"] for s in first.steps] == [0, 1]
    w = fmt.TraceWriter(d, header(trace_id="again"))
    assert fmt.STEPS in w.replaced
    w.add_snapshot({"tick": 5, "inventory": {}, "entities": []})
    w.add_step(step("only", snap_before=0, snap_after=0, tick0=5, tick1=5))
    w.close({"outcome": "complete"})
    t = fmt.Trace.open(d)
    assert t.id == "again"
    assert [(s["i"], s["step"]) for s in t.steps] == [(0, "only")]
    assert [k["k"] for k in t.snapshots] == [0]
    assert t.events == []
    assert t.echo == []
    assert t.ticks["crc_tick"].size == 0
    assert fmt.validate(d) == []


def test_a_second_writer_on_a_closed_trace_keeps_nothing_of_it(tmp_path):
    d = tmp_path / "t"
    write_trace(d, macro=True)  # closed: snapshots.jsonl.xz, echo.jsonl.xz, macro.npz, final.json
    (d / "notes.txt").write_text("not a trace file")
    (d / "ticks.tmp.npz").write_bytes(b"torn")
    w = fmt.TraceWriter(d, header())
    assert {fmt.SNAPSHOTS_XZ, fmt.ECHO_XZ, fmt.MACRO, fmt.FINAL, fmt.TICKS} <= set(w.replaced)
    assert sorted(p.name for p in d.iterdir()) == sorted(
        [fmt.HEADER, fmt.STEPS, fmt.SNAPSHOTS, fmt.EVENTS, fmt.ECHO, "notes.txt"]
    )
    t = fmt.Trace.open(d)  # the new recording, still open: nothing of the old one is read
    assert t.steps == []
    assert t.snapshots == []
    assert t.macro is None
    assert not t.closed
    w.close({"outcome": "incomplete"})
    assert fmt.validate(d) == []


def test_clear_trace_on_a_directory_without_one(tmp_path):
    assert fmt.clear_trace(tmp_path / "missing") == []
    (tmp_path / fmt.STEPS).mkdir()  # not a file: left alone
    assert fmt.clear_trace(tmp_path) == []


def test_snapshots_are_xz_after_close_and_plain_before(tmp_path):
    write_trace(tmp_path / "closed")
    assert (tmp_path / "closed" / fmt.SNAPSHOTS_XZ).exists()
    assert not (tmp_path / "closed" / fmt.SNAPSHOTS).exists()
    w = write_trace(tmp_path / "open", close=False)
    assert (tmp_path / "open" / fmt.SNAPSHOTS).exists()
    t = fmt.Trace.open(tmp_path / "open")  # a crashed recording is still readable
    assert len(t.snapshots) == 2
    assert not t.closed
    assert t.final == {}
    problems = fmt.validate(tmp_path / "open")
    assert any("did not close" in p for p in problems)
    w.flush_arrays()
    assert (tmp_path / "open" / fmt.TICKS).exists()
    w.close()


def test_macro_arrays(tmp_path):
    write_trace(tmp_path / "m", macro=True)
    t = fmt.Trace.open(tmp_path / "m")
    m = t.macro
    assert m["features"].shape == (3, 172)
    assert m["mask"].shape == (3, 108)
    assert m["action"].tolist() == [0, 1, 2]
    assert m["label"].tolist() == ["a0", "a1", "a2"]
    assert fmt.validate(tmp_path / "m") == []


def test_header_requires_fields(tmp_path):
    h = header()
    del h["seed"]
    with pytest.raises(fmt.TraceError, match="seed"):
        fmt.TraceWriter(tmp_path / "x", h)


def test_open_rejects_wrong_version_and_missing_header(tmp_path):
    with pytest.raises(fmt.TraceError, match="no header"):
        fmt.Trace.open(tmp_path)
    write_trace(tmp_path / "v")
    p = tmp_path / "v" / fmt.HEADER
    data = json.loads(p.read_text())
    data["format_version"] = 99
    p.write_text(json.dumps(data))
    with pytest.raises(fmt.TraceError, match="format version"):
        fmt.Trace.open(tmp_path / "v")
    assert fmt.validate(tmp_path / "v")[0].startswith("header:")
    assert fmt.validate(tmp_path / "nothing")[0].startswith("header:")


def test_validate_finds_problems(tmp_path):
    d = tmp_path / "bad"
    write_trace(d)
    # break the step indices, the snapshot references and the outcome
    steps = [json.loads(line) for line in (d / fmt.STEPS).read_text().splitlines()]
    steps[1]["i"] = 5
    steps[0]["outcome"] = "wat"
    steps[0]["snap_after"] = 9
    (d / fmt.STEPS).write_text("\n".join(json.dumps(s) for s in steps) + "\n")
    # a snapshot going back in time
    with lzma.open(d / fmt.SNAPSHOTS_XZ, "rt") as fh:
        snaps = [json.loads(line) for line in fh]
    snaps[1]["tick"] = 1
    with lzma.open(d / fmt.SNAPSHOTS_XZ, "wt") as fh:
        for s in snaps:
            fh.write(json.dumps(s) + "\n")
    problems = "\n".join(fmt.validate(d))
    assert "steps: record 1 has index 5" in problems
    assert "outcome 'wat'" in problems
    assert "snap_after 9 is out of range" in problems
    assert "goes back" in problems


def test_validate_bad_kind_and_seed(tmp_path):
    w = fmt.TraceWriter(
        tmp_path / "k", header(seed="seven", plan={"id": "p", "kind": "magic", "n_steps": 1})
    )
    w.close({})
    problems = "\n".join(fmt.validate(tmp_path / "k"))
    assert "plan.kind 'magic'" in problems
    assert "seed is not an integer" in problems


def test_validate_array_problems(tmp_path):
    d = tmp_path / "arr"
    write_trace(d)
    np.savez_compressed(
        d / fmt.TICKS,
        crc_tick=np.array([3, 2, 5], dtype=np.uint32),
        crc=np.array([1, 2], dtype=np.uint32),
        pos_tick=np.array([1], dtype=np.uint32),
        pos_x=np.array([1.0, 2.0], dtype=np.float32),
        pos_y=np.array([1.0, 2.0], dtype=np.float32),
    )
    problems = "\n".join(fmt.validate(d))
    assert "not strictly increasing" in problems
    assert "crc and crc_tick differ" in problems
    assert "pos arrays differ" in problems


def test_validate_macro_shape_mismatch(tmp_path):
    d = tmp_path / "mm"
    write_trace(d, macro=True)
    z = dict(np.load(d / fmt.MACRO))
    z["t0"] = z["t0"][:2]
    np.savez_compressed(d / fmt.MACRO, **z)
    assert any("macro: t0 has 2 rows" in p for p in fmt.validate(d))


def test_validate_unreadable_stream(tmp_path):
    d = tmp_path / "u"
    write_trace(d)
    (d / fmt.TICKS).write_bytes(b"not an npz")
    assert any("unreadable stream" in p for p in fmt.validate(d))


def test_scrub_removes_home_and_users():
    home = os.path.expanduser("~")
    assert fmt.scrub(f"{home}/.hermes/cache/scratch/x/y") == "$SCRATCH/x/y"
    assert fmt.scrub(f"{home}/src/a") == "$HOME/src/a"
    assert fmt.scrub("/home/someone/else/f") == "$HOME/else/f"
    nested = {"a": [f"{home}/z", {"b": "/home/q/r"}], "n": 3}
    assert fmt.scrub_obj(nested) == {"a": ["$HOME/z", {"b": "$HOME/r"}], "n": 3}
    assert fmt.scrub_obj((1, "/home/u/p")) == [1, "$HOME/p"]


def test_writer_scrubs_what_it_writes_and_validate_catches_leaks(tmp_path):
    home = os.path.expanduser("~")
    w = fmt.TraceWriter(tmp_path / "s", header(code={"git_sha": "x", "dir": f"{home}/src/r"}))
    w.add_event(1, "note", {"path": f"{home}/secret"})
    w.close({"workdir": f"{home}/w"})
    assert fmt.validate(tmp_path / "s") == []
    text = (tmp_path / "s" / fmt.HEADER).read_text()
    assert home not in text
    assert "$HOME/src/r" in text
    # a leak that bypassed the writer is found
    (tmp_path / "s" / fmt.EVENTS).write_text('{"tick":1,"type":"x","data":{"p":"/home/j/x"}}\n')
    assert any("contains '/home/'" in p for p in fmt.validate(tmp_path / "s"))


def test_outcome_of():
    assert fmt.outcome_of("verified", 1) == "accepted"
    assert fmt.outcome_of("verified", 3) == "recovered"
    assert fmt.outcome_of("verified", 1, deviations=1) == "deviation"
    assert fmt.outcome_of("failed", 1) == "failed"
    assert fmt.outcome_of("blocked", 0) == "failed"


def test_numpy_values_are_serialised(tmp_path):
    w = fmt.TraceWriter(tmp_path / "n", header())
    w.add_step(step("s", params={"a": np.int64(3), "b": np.float32(1.5), "c": {"x", "y"}}))
    w.close({"n": np.int32(4)})
    t = fmt.Trace.open(tmp_path / "n")
    assert t.steps[0]["params"] == {"a": 3, "b": 1.5, "c": ["x", "y"]}
    assert t.final == {"n": 4}


def test_unserialisable_value_raises(tmp_path):
    w = fmt.TraceWriter(tmp_path / "bad", header())
    bad = step("s", params={"o": object()})
    with pytest.raises(TypeError):
        w.add_step(bad)


def test_torn_last_line_is_skipped(tmp_path):
    w = write_trace(tmp_path / "torn", close=False)
    w.add_step(step("s3"))
    with (tmp_path / "torn" / fmt.STEPS).open("a") as fh:
        fh.write('{"i": 3, "step": "half')
    t = fmt.Trace.open(tmp_path / "torn")
    assert len(t.steps) == 3
    w.close()


def test_close_twice_and_context_manager(tmp_path):
    with fmt.TraceWriter(tmp_path / "c", header()) as w:
        w.add_snapshot({"tick": 1})
    w.close()  # the second close is a no-op
    trace = fmt.Trace.open(tmp_path / "c")
    assert trace.closed


def test_empty_streams_leave_no_stray_files(tmp_path):
    fmt.TraceWriter(tmp_path / "e", header()).close({})
    names = {p.name for p in (tmp_path / "e").iterdir()}
    assert fmt.SNAPSHOTS not in names
    assert fmt.ECHO not in names
    t = fmt.Trace.open(tmp_path / "e")
    assert t.snapshots == [] and t.echo == [] and t.steps == [] or t.steps == []


@pytest.mark.parametrize("name", ["epoch-01", "t_1.2", "a"])
def test_plain_name_accepts_one_path_component(name):
    assert fmt.plain_name(name) == name


@pytest.mark.parametrize("name", ["../x", "a/b", "/abs", "..", "a..b", "", ".hidden", "a\nb"])
def test_plain_name_rejects_anything_that_could_leave_the_directory(name):
    with pytest.raises(fmt.TraceError):
        fmt.plain_name(name)
