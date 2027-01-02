"""The backfill converter against fake run directories (no game, no video decoding)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from az.traces import backfill, gui, labels
from az.traces import format as fmt

NAMES = gui.Names(frozenset({"stone-furnace", "wooden-chest"}), frozenset({"iron-ore"}))
T0 = 1_000_000.0  # wall clock of the video's first frame


def ent(name, x, y, **kw) -> dict:
    return {"name": name, "x": x, "y": y, "direction": None, "recipe": None, **kw}


def entry(step, kind, tick0, tick1, t=None, delta=None, checks=None, **kw) -> dict:
    rec = {
        "step": step,
        "kind": kind,
        "status": "verified",
        "attempts": 1,
        "verdict": "pass",
        "checks": checks or [],
        "delta": delta or {},
        "duration": (tick1 - tick0) / 60.0,
        "detail": "",
        "milestone": step.split("-")[0].upper(),
        "tick0": tick0,
        "tick1": tick1,
        **kw,
    }
    if t is not None:
        rec["t"] = t
    return rec


def journal() -> list[dict]:
    """Four played steps: walk, mine, place, a failed take; the character shows in two deltas."""
    return [
        entry(
            "m1-0001-walk",
            "walk",
            100,
            400,
            t=T0 + 12.0,
            delta={
                "entities": {
                    "added": [
                        ent("character", 4.0, 0.0, contents={"stone-furnace": 1, "wood": 1}),
                        ent("tree-01", 9.0, 9.0),
                        ent("iron-ore", 5.0, 0.0),
                    ],
                    "removed": [ent("character", 0.0, 0.0, contents={"wood": 1})],
                }
            },
        ),
        entry(
            "m1-0002-mine",
            "mine_resource",
            406,
            900,
            t=T0 + 20.0,
            delta={"inventory": {"iron-ore": 5, "wood": -1}},
        ),
        entry(
            "m1-0003-place",
            "place",
            906,
            1000,
            t=T0 + 23.5,
            delta={
                "inventory": {"stone-furnace": -1},
                "entities": {
                    "added": [ent("stone-furnace", 2.0, 2.0, direction=0, fuel={"coal": 1})],
                    "removed": [ent("tree-99", 1.0, 1.0)],
                },
            },
            checks=[
                {
                    "cond": {"kind": "researched", "args": {"tech": "steam-power"}},
                    "verdict": "pass",
                    "detail": "steam-power researched",
                }
            ],
            attempts=2,
        ),
        entry(
            "m2-0004-take",
            "take",
            1006,
            1100,
            t=T0 + 30.0,
            status="failed",
            verdict="fail",
            delta={
                "entities": {
                    "added": [ent("character", 2.5, 1.0, contents={"iron-ore": 5})],
                    "changed": [ent("stone-furnace", 2.0, 2.0, direction=4, recipe="iron-plate")],
                }
            },
        ),
    ]


MISSION = {
    "name": "speedrun-m2",
    "steps": [
        {"id": "m1-0001-walk", "kind": "walk", "params": {"x": 4.0, "y": 0.0}},
        {"id": "m1-0002-mine", "kind": "mine_resource", "params": {"resource": "iron-ore"}},
        {"id": "m1-0003-place", "kind": "place", "params": {"entity": "stone-furnace"}},
        {"id": "m2-0004-take", "kind": "take", "params": {"item": "iron-plate", "count": 5}},
    ],
}

SRT = """1
00:00:00,000 --> 00:00:05,000
run-x  wall 0:00:00  tick -  -  booting

2
00:00:05,000 --> 00:00:12,000
run-x  wall 0:00:05  tick 100 (game 0:00:01)  x10  M1  m1-0001-walk walk(x=4.0, y=0.0)

3
00:00:12,000 --> 00:00:20,000
run-x  wall 0:00:12  tick 406  x10  M1  m1-0002-mine mine_resource(resource='iron-ore')

4
00:00:20,000 --> 00:00:23,500
run-x  wall 0:00:20  tick 906  x10  M1  m1-0003-place place(entity='stone-furnace', x=2.0, y=2.0

5
00:00:23,500 --> 00:00:30,000
run-x  wall 0:00:23  tick 1006  x10  M1 (reached M1)  m2-0004-take take(count=5, item='iron-plate')
"""

LOG = """14:23:37 [speedrun] starting inventory, from memory: {'stone-furnace': 1, 'wood': 1}
14:23:40 [engine] m1-0001-walk walk(x=4.0, y=0.0)
14:23:50 [engine] m1-0003-place place(entity='stone-furnace', x=2.0, y=2.0)
"""


def report(steps=None, **kw) -> dict:
    rep = {
        "mission": "speedrun-m2",
        "complete": False,
        "total_steps": 4,
        "milestones_reached": ["M1"],
        "milestone_ticks": {"M1": 1000},
        "furthest_milestone": "M1",
        "stopped_at": "m2-0004-take",
        "stop_reason": "take did not verify",
        "recoveries": [],
        "seed": 424242,
        "through": "M2",
        "fast": 10,
        "pristine": False,
        "git_commit": "abc123",
        "git_dirty": False,
        "workdir": "/home/someone/.cache/factorio-bot/runs/run-x",
        "from_checkpoint": None,
        "video": {
            "dir": "/home/someone/Videos/run-x",
            "parts": [{"ok": True, "frames": 300, "duration_s": 30.0}],
        },
    }
    if steps is not None:
        rep["steps"] = steps
    rep.update(kw)
    return rep


def make_run(root: Path, run_id="run-20260101-000000", *, with_journal=True, with_video=True):
    run_dir = root / "runs" / run_id
    video_dir = root / "videos" / run_id
    entries = journal()
    if with_journal:
        run_dir.mkdir(parents=True)
        (run_dir / "journal.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in entries) + '{"torn'
        )
        (run_dir / "mission.json").write_text(json.dumps(MISSION))
        (run_dir / "run.log").write_text(LOG)
        (run_dir / "report.json").write_text(json.dumps(report()))
    if with_video:
        video_dir.mkdir(parents=True)
        (video_dir / "run.mp4").write_bytes(b"not really a video")
        (video_dir / "run.srt").write_text(SRT)
        stripped = [{k: v for k, v in e.items() if k != "t"} for e in entries]
        (video_dir / "report.json").write_text(json.dumps(report(stripped)))
    return run_dir if with_journal else None, video_dir if with_video else None


def convert(tmp_path, **kw):
    run_dir, video_dir = make_run(tmp_path, **kw)
    src = backfill.load_source("run-20260101-000000", run_dir, video_dir)
    assert backfill.usable(src)[0]
    row = backfill.convert(src, tmp_path / "out" / src.run_id, NAMES)
    return src, row, fmt.Trace.open(tmp_path / "out" / src.run_id)


def test_a_full_run_becomes_a_valid_trace_with_steps_video_offsets_and_outcome(tmp_path):
    src, row, t = convert(tmp_path)
    assert src.entries_from == "journal" and src.found["video"] and src.found["run_log"]
    assert row["validation"] == [] and fmt.validate(t.dir) == []
    h = t.header
    assert h["backend"] == "gui" and h["speed"] == 10.0 and h["seed"] == 424242
    assert h["pristine"] is False and h["code"] == {"git_sha": "abc123", "dirty": False}
    assert h["recorder"]["name"] == "az.traces.backfill"
    assert h["recorder"]["capabilities"]["snapshots"] == "reconstructed"
    assert h["recorder"]["sources"]["steps"] == "journal"
    assert h["video"] == {
        "file": "run-20260101-000000/run.mp4",
        "fps": 10.0,
        "frames": 300,
        "duration_s": 30.0,
    }
    assert [s["step"] for s in t.steps] == [s["id"] for s in MISSION["steps"]]
    assert [s["params"] for s in t.steps] == [s["params"] for s in MISSION["steps"]]
    assert {s["params_from"] for s in t.steps} == {"mission"}
    assert [s["outcome"] for s in t.steps] == ["accepted", "accepted", "recovered", "failed"]
    assert [(s["tick0"], s["tick1"]) for s in t.steps][1] == (406, 900)
    # video: the subtitle that names the step, to the next one
    assert [s["video"]["t0"] for s in t.steps] == [5.0, 12.0, 20.0, 23.5]
    assert [s["video"]["t1"] for s in t.steps] == [12.0, 20.0, 23.5, 30.0]
    assert t.steps[1]["video"]["frame0"] == 120 and t.steps[1]["video"]["frame1"] == 200
    assert t.steps[1]["wall_s"] == 8.0 and t.steps[1]["wall0"] == T0 + 12.0
    assert t.steps[2]["checks"][0]["kind"] == "researched"
    assert t.final["stop_reason"] == "take did not verify" and t.final["outcome"] == "incomplete"
    assert t.milestones == {"M1": 1000}
    q = t.final["backfill"]
    assert q["steps"] == 4 and q["steps_with_video_offset"] == 4 and q["steps_with_params"] == 4
    assert q["video_start_wall"] == T0
    assert "/home/" not in (t.dir / fmt.FINAL).read_text()


def test_the_world_is_rebuilt_from_the_deltas_and_says_it_is_a_reconstruction(tmp_path):
    _src, row, t = convert(tmp_path)
    snaps = t.snapshots
    assert len(snaps) == 5 and {s["source"] for s in snaps} == {"reconstructed"}
    assert [s["tick"] for s in snaps] == [100, 400, 900, 1000, 1100]
    # the run log's starting inventory, then the deltas
    assert snaps[0]["inventory"] == {"stone-furnace": 1, "wood": 1}
    assert snaps[0]["pos"] is None and snaps[0]["known"] == {"inventory": True, "pos": False}
    assert snaps[1]["pos"] == [4.0, 0.0]
    assert snaps[1]["natural"] == {"tree-01": 1} and snaps[1]["resources"] == {"iron-ore": 1}
    assert snaps[2]["inventory"] == {"stone-furnace": 1, "iron-ore": 5}
    assert snaps[3]["inventory"] == {"iron-ore": 5}
    assert snaps[3]["entities"][0]["name"] == "stone-furnace"
    assert snaps[3]["entities"][0]["fuel"] == {"coal": 1}
    assert snaps[3]["research"]["researched"] == ["steam-power"]
    assert snaps[4]["entities"][0]["dir"] == 4 and snaps[4]["entities"][0]["recipe"] == "iron-plate"
    assert snaps[4]["pos"] == [2.5, 1.0]
    # the character was seen twice, and both times its contents agreed with the deltas
    assert row["inventory_rebases"] == 2 and row["inventory_rebase_mismatches"] == 0
    assert row["entity_removals_of_unknown"] == 1  # tree-99 was in view before the run began
    assert (t.steps[0]["snap_before"], t.steps[0]["snap_after"]) == (0, 1)
    assert (t.steps[3]["snap_before"], t.steps[3]["snap_after"]) == (3, 4)
    assert list(t.ticks["pos_tick"]) == [400, 900, 1000, 1100]
    ls = labels.compute("L1_action", t)
    assert [ls.classes[i] for i in ls.y] == ["walk", "mine_resource", "place", "take"]


def test_a_run_with_only_its_video_directory_is_converted_from_the_report(tmp_path):
    src, row, t = convert(tmp_path, with_journal=False)
    assert src.entries_from == "report" and not src.found["run_log"]
    assert row["validation"] == [] and row["video_start_wall"] is None
    # parameters come from the subtitles; the one cut at the line limit does not parse
    assert t.steps[0]["params"] == {"x": 4.0, "y": 0.0} and t.steps[0]["params_from"] == "subtitles"
    assert t.steps[2]["params"] == {} and t.steps[2]["params_from"] is None
    assert row["steps_with_params"] == 3 and row["steps_with_video_offset"] == 4
    assert t.steps[0]["wall0"] is None and t.steps[0]["wall_s"] == 7.0
    # no run log: the inventory is unknown until the character is seen
    assert t.snapshots[0]["known"]["inventory"] is False
    assert t.snapshots[1]["known"]["inventory"] is True
    assert row["inventory_rebase_mismatches"] == 0


def test_a_run_without_video_still_converts_and_has_no_offsets(tmp_path):
    _src, row, t = convert(tmp_path, with_video=False)
    assert row["steps_with_video_offset"] == 0 and t.header["video"] is None
    assert all(s["video"] is None and s["wall_s"] is None for s in t.steps)
    assert t.header["recorder"]["capabilities"]["video"] is False


def test_steps_carried_from_a_checkpoint_are_replayed_into_the_state_not_recorded(tmp_path):
    run_dir, video_dir = make_run(tmp_path)
    entries = journal()
    entries[0]["detail"] = "from checkpoint M1-run-a: walked"
    entries[1]["detail"] = "from checkpoint M1-run-a: mined"
    skipped = {"step": "m0-0000-x", "kind": "walk", "status": "verified-earlier"}
    (run_dir / "journal.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in [skipped, *entries])
    )
    (run_dir / "report.json").write_text(
        json.dumps(report(from_checkpoint={"dir": "/home/someone/ck", "milestone": "M1"}))
    )
    src = backfill.load_source("run-20260101-000000", run_dir, video_dir)
    row = backfill.convert(src, tmp_path / "out", NAMES)
    t = fmt.Trace.open(tmp_path / "out")
    assert [s["step"] for s in t.steps] == ["m1-0003-place", "m2-0004-take"]
    assert row["carried_entries_replayed"] == 3
    # what the checkpoint's steps did is in the first snapshot
    assert t.snapshots[0]["inventory"] == {"iron-ore": 5, "stone-furnace": 1}
    assert t.snapshots[0]["resources"] == {"iron-ore": 1}
    assert t.header["resumed_from"]["dir"] == "$HOME/ck"
    assert fmt.validate(t.dir) == []


def test_a_report_lists_steps_in_mission_order_and_the_trace_in_the_order_played(tmp_path):
    entries = journal()
    entries[0]["tick0"], entries[0]["tick1"] = 2000, 2100  # the walk was played again later
    assert [e["step"] for e in backfill.played(entries)] == [
        "m1-0002-mine",
        "m1-0003-place",
        "m2-0004-take",
        "m1-0001-walk",
    ]
    no_tick0 = [{"step": "a", "status": "verified", "tick1": 5}]
    assert backfill.played(no_tick0) == no_tick0


def test_runs_that_cannot_be_converted_say_why(tmp_path):
    empty = backfill.RunSource("run-a")
    assert backfill.usable(empty) == (False, "no journal and no step list in a report")
    slim = backfill.RunSource(
        "run-b", entries=[{"step": "a", "kind": "walk", "status": "verified"}]
    )
    assert backfill.usable(slim)[1].startswith("slim journal only: no game ticks")
    ticks = backfill.RunSource("run-c", entries=[{"step": "a", "status": "verified", "tick0": 1}])
    assert backfill.usable(ticks)[1].startswith("slim journal only: game ticks but no observed")
    carried = backfill.RunSource(
        "run-d", entries=[{"step": "a", "status": "verified-earlier", "delta": {}}]
    )
    assert backfill.usable(carried)[1].startswith("no step played by this run")


def test_backfill_converts_what_it_can_and_reports_the_rest(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # CLI paths must lie in the cwd, repo, cache or scratch
    make_run(tmp_path)
    make_run(tmp_path, "run-20260102-000000", with_journal=False)
    (tmp_path / "runs" / "run-20260103-000000").mkdir()  # a run directory with nothing in it
    (tmp_path / "runs" / "not-a-run").mkdir()
    (tmp_path / "runs" / "stray.txt").write_text("x")
    arch = tmp_path / "arch"
    arch.mkdir()
    slim = {
        "run": "run-20251212-095604",
        "report": {"milestone_ticks": {"M1": 9}},
        "run_log": "x",
        "journal": [{"step": "m1-0001-walk", "kind": "walk", "status": "verified"}],
        "mission": MISSION,
    }
    with gzip.open(arch / "run-20251212-095604.json.gz", "wt") as fh:
        json.dump(slim, fh)
    with gzip.open(arch / "run-20260101-000000.json.gz", "wt") as fh:
        json.dump({**slim, "run": "run-20260101-000000"}, fh)  # already converted: skipped
    (arch / "broken.json.gz").write_bytes(b"not gzip")
    out = tmp_path / "out"
    code = backfill.main(
        [
            "--runs",
            str(tmp_path / "runs"),
            "--videos",
            str(tmp_path / "videos"),
            "--videos",
            str(tmp_path / "no-such-dir"),
            "--archives",
            str(arch),
            "--archives",
            str(tmp_path / "no-such-dir"),
            "--out",
            str(out),
            "--report",
            str(out / "backfill.json"),
        ]
    )
    assert code == 0
    rep = json.loads((out / "backfill.json").read_text())
    assert rep["runs_found"] == 5 and rep["runs_usable"] == 2
    assert rep["steps_usable"] == 8 and rep["steps_with_video_offset"] == 8
    by = {r["run"]: r for r in rep["runs"]}
    assert by["run-20260103-000000"]["why"] == "no journal and no step list in a report"
    assert by["run-20251212-095604"]["usable"] is False
    assert by["run-20251212-095604"]["found"]["archive"] is True
    assert by["broken"]["why"] == "no journal and no step list in a report"
    assert fmt.validate(out / "run-20260101-000000") == []
    assert fmt.validate(out / "run-20260102-000000") == []
    said = capsys.readouterr().out
    assert "2 of 5 runs usable, 8 steps (8 with a video offset)" in said
    assert "run-20251212-095604: unusable: slim journal only" in said


def test_parse_call_reads_a_step_description_and_refuses_anything_else():
    assert backfill.parse_call("walk(x=1.5, y=-2)") == ("walk", {"x": 1.5, "y": -2})
    assert backfill.parse_call("place(belted=True, entity='a-b', direction=4)") == (
        "place",
        {"belted": True, "entity": "a-b", "direction": 4},
    )
    assert backfill.parse_call("walk(x=1.5, y=") is None  # cut by the subtitle's line limit
    assert backfill.parse_call("walk(1.5)") is None
    assert backfill.parse_call("walk(x=os.getcwd())") is None
    assert backfill.parse_call("walk(**{'x': 1})") is None
    assert backfill.parse_call("a.b(x=1)") is None
    assert backfill.parse_call("42") is None


def test_the_starting_inventory_line_and_odd_inputs():
    assert backfill.start_inventory(LOG) == {"stone-furnace": 1, "wood": 1}
    assert backfill.start_inventory("nothing here") is None
    bad = "x [speedrun] starting inventory, from memory: {'a': }"
    assert backfill.start_inventory(bad) is None
    assert backfill.start_inventory("starting inventory, from memory: {1, 2}") is None
    assert backfill.subtitles("1\n00:00:01,500 --> 00:00:02,000\nno step here\n") == []
    assert backfill.video_start_wall([], []) is None


def test_a_repeated_step_has_one_subtitle_and_so_one_video_offset(tmp_path):
    run_dir, video_dir = make_run(tmp_path)
    entries = journal()
    again = dict(entries[1], tick0=1200, tick1=1300, t=T0 + 40.0)
    (run_dir / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in [*entries, again]))
    src = backfill.load_source("run-20260101-000000", run_dir, video_dir)
    row = backfill.convert(src, tmp_path / "out", NAMES)
    t = fmt.Trace.open(tmp_path / "out")
    assert row["steps"] == 5 and row["steps_with_video_offset"] == 4
    assert t.steps[4]["step"] == "m1-0002-mine" and t.steps[4]["video"] is None
    # the last named step has no next subtitle: its end comes from the journal's wall stamp
    assert t.steps[3]["video"]["t1"] == 30.0


def test_a_zero_length_video_is_no_video(tmp_path):
    _run_dir, video_dir = make_run(tmp_path)
    (video_dir / "run.mp4").write_bytes(b"")
    assert backfill._video_info(report(), video_dir) is None
    (video_dir / "run.mp4").write_bytes(b"x")
    assert backfill._video_info({}, video_dir)["fps"] == 10.0  # no probe in the report


def test_a_sighting_that_disagrees_with_the_deltas_is_counted_and_wins():
    world = backfill.World(NAMES, {"wood": 1})
    world.apply({"delta": {"inventory": {"wood": -3, "coal": 2}}})
    assert world.inventory == {"coal": 2} and world.negative_items == 1
    seen = {"added": [ent("character", 1.0, 1.0, contents={"coal": 5, "wood": 0})]}
    world.apply({"delta": {"entities": seen}})
    assert world.inventory == {"coal": 5} and world.rebase_mismatches == 1
    world.apply({"delta": {"entities": {"added": [ent("character", 2.0, 1.0)]}}})
    assert world.pos == (2.0, 1.0) and world.rebases == 1  # no contents: only the position
    unknown = backfill.World(NAMES, None)
    unknown.apply({"delta": {"inventory": {"wood": -1}}})
    assert unknown.inventory == {} and unknown.negative_items == 0  # nothing known to contradict


def test_without_the_mission_file_the_run_log_gives_the_parameters(tmp_path):
    run_dir, video_dir = make_run(tmp_path)
    (run_dir / "mission.json").unlink()
    src = backfill.load_source("run-20260101-000000", run_dir, video_dir)
    params, origin = backfill.params_by_step(src)
    assert origin == {
        "m1-0001-walk": "run log",
        "m1-0003-place": "run log",  # the subtitle of this one is cut; the log has it whole
        "m1-0002-mine": "subtitles",
        "m2-0004-take": "subtitles",
    }
    assert params["m1-0003-place"] == {"entity": "stone-furnace", "x": 2.0, "y": 2.0}


def test_backfill_cli_refuses_paths_outside_the_allowed_roots(tmp_path, monkeypatch):
    from factorio_bot.safepath import UnsafePathError

    monkeypatch.chdir(tmp_path)
    ok_out = str(tmp_path / "out")
    for argv in (
        ["--out", "/etc/evil"],
        ["--out", ok_out, "--report", "/etc/evil.json"],
        ["--runs", "/etc", "--out", ok_out],
        ["--videos", "/etc", "--out", ok_out],
        ["--archives", "/etc", "--out", ok_out],
    ):
        with pytest.raises(UnsafePathError):
            backfill.main(argv)
