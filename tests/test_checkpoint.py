"""Milestone checkpoints (live/checkpoint.py): capture, resume planning, seeding."""

import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from live import checkpoint as ck  # noqa: E402
from live import engine as eng  # noqa: E402
from live import mission as m  # noqa: E402
from live import speedrun  # noqa: E402
from live.supervisor import rollback_journal  # noqa: E402


def craft(sid: str, ms: str, item: str = "iron-gear-wheel") -> m.Step:
    return m.Step(
        id=sid,
        kind="craft",
        params={"item": item, "count": 1},
        expect=[m.has_item("iron-plate", 0)],
        milestone=ms,
    )


def mission(extra_m1: bool = False, m1_item: str = "iron-gear-wheel") -> m.Mission:
    steps = [craft("m1-a", "M1"), craft("m1-b", "M1", m1_item)]
    if extra_m1:
        steps.append(craft("m1-c", "M1"))
    steps += [craft("m2-a", "M2"), craft("m2-b", "M2"), craft("m3-a", "M3")]
    return m.Mission(name="t", steps=steps, meta={"config": {"labs": 1}})


def journal_line(sid: str, t: float, status: str = eng.VERIFIED) -> str:
    return json.dumps({"t": t, "step": sid, "status": status, "detail": "ok"})


def make_save(path: Path, mtime: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("level.dat", b"x" * 64)
    os.utime(path, (mtime, mtime))
    return path


def make_run(tmp_path: Path, times: dict[str, float]) -> Path:
    """A run directory whose journal verified each step at the given time."""
    run = tmp_path / "run-1"
    run.mkdir()
    mission().save(run / "mission.json")
    (run / "map.json").write_text("{}")
    (run / "journal.jsonl").write_text("".join(journal_line(s, t) + "\n" for s, t in times.items()))
    return run


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


# -- capture -----------------------------------------------------------------


def test_a_checkpoint_waits_for_the_first_autosave_after_the_milestone(tmp_path):
    run = make_run(tmp_path, {"m1-a": 100, "m1-b": 110, "m2-a": 130})
    saves = run / "game" / "saves"
    make_save(saves / "_autosave1.zip", 105)  # before M1 was complete
    clock = Clock(111)
    cp = ck.Checkpointer(
        run, tmp_path / "ckpt", info={"fast": 10}, log=lambda *_: None, clock=clock
    )
    cp.observe("step", craft("m1-b", "M1"))
    cp.observe("milestone", craft("m1-b", "M1"))
    clock.t = 125
    cp.observe("result", craft("m2-a", "M2"))
    assert cp.written == {} and cp.pending == [("M1", 111)]

    make_save(saves / "_autosave2.zip", 124.5)  # just written: may be incomplete
    cp.poll()
    assert cp.written == {}

    clock.t = 140
    cp.poll()
    dest = cp.written["M1"]
    assert dest == tmp_path / "ckpt" / "M1-run-1" and cp.pending == []
    meta = ck.load_checkpoint(dest)
    assert meta["milestone"] == "M1" and meta["run_id"] == "run-1"
    assert meta["source_save"] == "_autosave2.zip" and meta["fast"] == 10
    assert meta["milestones_reached"] == ["M1"] and meta["config"] == {"labs": 1}
    # m2-a was verified after the save: it is not in the checkpoint's journal
    kept = [json.loads(x)["step"] for x in (dest / "journal.jsonl").read_text().splitlines()]
    assert kept == ["m1-a", "m1-b"]
    assert (dest / "save.zip").stat().st_mtime == pytest.approx(124.5)


def test_a_save_older_than_the_milestone_is_refused(tmp_path):
    run = make_run(tmp_path, {"m1-a": 100, "m1-b": 110})
    save = make_save(run / "game" / "saves" / "_autosave1.zip", 105)
    with pytest.raises(ck.CheckpointError, match="predates M1"):
        ck.write_checkpoint(run, "M1", save, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt" / "M1-run-1").exists()


def test_a_truncated_save_is_refused(tmp_path):
    run = make_run(tmp_path, {"m1-a": 100, "m1-b": 110})
    save = run / "game" / "saves" / "_autosave1.zip"
    save.parent.mkdir(parents=True)
    save.write_bytes(b"PK\x03\x04 half a file")
    os.utime(save, (120, 120))
    with pytest.raises(ck.CheckpointError, match="not a complete zip"):
        ck.write_checkpoint(run, "M1", save, tmp_path / "ckpt")


def test_flush_waits_for_the_autosave_after_the_last_milestone(tmp_path):
    run = make_run(tmp_path, {"m1-a": 100, "m1-b": 110})
    clock = Clock(111)
    cp = ck.Checkpointer(run, tmp_path / "ckpt", log=lambda *_: None, clock=clock)
    cp.observe("step", craft("m1-b", "M1"))
    cp.observe("milestone", craft("m1-b", "M1"))
    slept = []

    def sleep(s):
        slept.append(s)
        clock.t += s
        if len(slept) == 3:  # the game autosaves while we wait
            make_save(run / "game" / "saves" / "_autosave3.zip", clock.t)

    cp.flush(timeout=60, sleep=sleep, step=2.0)
    assert "M1" in cp.written and len(slept) == 4  # 3 to the save, 1 to let it settle


def test_flush_gives_up_after_its_timeout_and_says_so(tmp_path):
    run = make_run(tmp_path, {"m1-a": 100, "m1-b": 110})
    lines = []
    cp = ck.Checkpointer(run, tmp_path / "ckpt", log=lines.append, clock=Clock(111))
    cp.observe("step", craft("m1-b", "M1"))
    cp.observe("milestone", craft("m1-b", "M1"))
    cp.flush(timeout=4, sleep=lambda s: None, step=2.0)
    assert cp.written == {} and any("no autosave after it" in x for x in lines)


def test_milestones_adopted_from_the_journal_are_not_checkpointed_again(tmp_path):
    """A resumed run announces its adopted milestones before it plays a step."""
    run = make_run(tmp_path, {"m1-a": 100, "m1-b": 110})
    make_save(run / "game" / "saves" / "_autosave1.zip", 200)
    cp = ck.Checkpointer(run, tmp_path / "ckpt", log=lambda *_: None, clock=Clock(150))
    cp.observe("milestone", craft("m1-b", "M1"))  # adopted
    cp.observe("step", craft("m2-a", "M2"))
    cp.observe("result", craft("m2-a", "M2"))
    assert cp.pending == [] and cp.written == {}


def test_prune_keeps_the_newest_checkpoint_of_each_milestone(tmp_path):
    root = tmp_path / "ckpt"
    for i, name in enumerate(["M3-run-a", "M3-run-b", "M5-run-a", "M3-run-c"]):
        d = root / name
        d.mkdir(parents=True)
        (d / "checkpoint.json").write_text("{}")
        (d / "save.zip").write_bytes(b"x" * 1000)
        os.utime(d, (1000 + i, 1000 + i))
    gone = ck.prune(root, cap=2500, log=lambda *_: None)
    assert [d.name for d in gone] == ["M3-run-a", "M3-run-b"]
    assert sorted(d.name for d in root.iterdir()) == ["M3-run-c", "M5-run-a"]


# -- resume ------------------------------------------------------------------


def make_checkpoint(tmp_path: Path, verified: list[str]) -> Path:
    d = tmp_path / "ckpt" / "M1-run-1"
    d.mkdir(parents=True)
    mission().save(d / "mission.json")
    (d / "map.json").write_text("{}")
    (d / "journal.jsonl").write_text(
        "".join(journal_line(s, 100 + i) + "\n" for i, s in enumerate(verified))
        + journal_line("m2-b", 50, status="failed")
        + "\n"
    )
    make_save(d / "save.zip", 200)
    (d / "checkpoint.json").write_text(
        json.dumps({"milestone": "M1", "run_id": "run-1", "fast": None, "pristine": True})
    )
    return d


def test_resume_skips_the_reached_milestones_and_unchanged_verified_steps(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b", "m2-a"])
    plan = ck.prepare_resume(src, mission())
    assert plan.reached == ["M1"] and plan.keep == {"m1-a", "m1-b", "m2-a"}
    assert plan.dropped == []


def test_a_changed_step_in_a_reached_milestone_refuses_the_resume(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b"])
    with pytest.raises(ck.CheckpointError, match="m1-b is compiled differently"):
        ck.prepare_resume(src, mission(m1_item="copper-cable"))


def test_a_step_added_to_a_reached_milestone_refuses_the_resume(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b"])
    with pytest.raises(ck.CheckpointError, match="adds steps"):
        ck.prepare_resume(src, mission(extra_m1=True))


def test_a_removed_step_in_a_reached_milestone_refuses_the_resume(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b"])
    new = mission()
    new.steps = [s for s in new.steps if s.id != "m1-a"]
    with pytest.raises(ck.CheckpointError, match="m1-a is no longer compiled"):
        ck.prepare_resume(src, new)


def test_a_verified_step_past_the_milestone_that_changed_is_played_again(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b", "m2-a"])
    new = mission()
    new.steps[2] = craft("m2-a", "M2", "copper-cable")
    plan = ck.prepare_resume(src, new)
    assert plan.keep == {"m1-a", "m1-b"} and plan.dropped == ["m2-a"]


class Recorder:
    """A backend that does every craft and remembers which."""

    def __init__(self):
        self.done: list[str] = []

    def observe(self):
        return m.WorldView()

    def do_craft(self, step):
        self.done.append(step.id)


def test_a_seeded_run_plays_only_the_steps_after_the_checkpoint(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b", "m2-a"])
    plan = ck.prepare_resume(src, mission())
    work = tmp_path / "run-2"
    save = ck.seed_workdir(src, work, plan)
    assert save == work / "game-save.zip" and save.exists()
    seeded = work / "game" / "saves" / ck.SEEDED_SAVE
    assert ck.newest_autosave(work / "game") == seeded
    # cmd_run's resume path rolls the journal back to the newest autosave:
    # the seeded journal is already cut there, so nothing is rolled back
    assert rollback_journal(work / "journal.jsonl", seeded.stat().st_mtime) == 0

    backend = Recorder()
    report = eng.Engine(backend, journal=work / "journal.jsonl", log=lambda *_: None).run(
        m.Mission.load(work / "mission.json"), resume=True
    )
    assert backend.done == ["m2-b", "m3-a"]
    assert [r.status for r in report.results[:3]] == [eng.SKIPPED] * 3


def test_seeding_never_overwrites_a_run(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b"])
    plan = ck.prepare_resume(src, mission())
    work = tmp_path / "run-2"
    ck.seed_workdir(src, work, plan)
    with pytest.raises(ck.CheckpointError, match="already holds a run"):
        ck.seed_workdir(src, work, plan)


def test_an_incomplete_checkpoint_directory_is_named(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a"])
    (src / "map.json").unlink()
    with pytest.raises(ck.CheckpointError, match="missing map.json"):
        ck.load_checkpoint(src)


# -- the speedrun side -------------------------------------------------------


def test_a_fast_checkpoint_needs_a_fast_run(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b"])
    meta = json.loads((src / "checkpoint.json").read_text())
    (src / "checkpoint.json").write_text(json.dumps({**meta, "fast": 10, "pristine": False}))
    args = speedrun.argparse.Namespace(from_checkpoint=str(src), through="M3")
    with pytest.raises(ck.CheckpointError, match="pass --fast 10"):
        speedrun.seed_from_checkpoint(args, tmp_path / "run-2", None, lambda *_: None)


def test_a_checkpoint_without_a_compile_config_is_refused(tmp_path):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b"])
    args = speedrun.argparse.Namespace(from_checkpoint=str(src), through="M3")
    with pytest.raises(ck.CheckpointError, match="no compile config"):
        speedrun.seed_from_checkpoint(args, tmp_path / "run-2", None, lambda *_: None)


def test_from_checkpoint_recompiles_and_seeds(tmp_path, monkeypatch):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b", "m2-a"])
    meta = json.loads((src / "checkpoint.json").read_text())
    cfg = {"labs": 3, "start_inventory": {"wood": 1}, "hand_craft_limit": 25.0}
    (src / "checkpoint.json").write_text(json.dumps({**meta, "config": cfg}))
    seen = {}

    def fake_compile(terrain, config, through, say):
        seen["config"] = config
        seen["through"] = through
        return mission(), "M3", None

    def fake_nests(save, workdir, known, say):
        seen["nests_from"] = save
        return [*(known or []), {"name": "biter-spawner", "x": -174.5, "y": 173.5}]

    monkeypatch.setattr(speedrun, "compile_furthest", fake_compile)
    monkeypatch.setattr(speedrun, "read_nests", fake_nests)
    monkeypatch.setattr(
        speedrun.SimMap, "from_oracle", staticmethod(lambda db: seen.update(map=dict(db)))
    )
    args = speedrun.argparse.Namespace(from_checkpoint=str(src), through="M5")
    out = speedrun.seed_from_checkpoint(args, tmp_path / "run-2", None, lambda *_: None)
    # the nests come from the checkpoint's own save, reach the compiler's map and the run's
    assert seen["nests_from"] == src / "save.zip"
    assert seen["map"]["nests"] == [{"name": "biter-spawner", "x": -174.5, "y": 173.5}]
    assert (
        json.loads((tmp_path / "run-2" / "map.json").read_text())["nests"] == seen["map"]["nests"]
    )
    assert out["milestone"] == "M1" and out["skipped_steps"] == 3 and out["pristine"] is True
    assert seen["through"] == "M5" and seen["config"].labs == 3
    assert seen["config"].start_inventory == {"wood": 1}
    saved = m.Mission.load(tmp_path / "run-2" / "mission.json")
    assert saved.meta["config"] == cfg and saved.meta["plan"]["planned_through"] == "M3"


def test_enemies_from_names_the_save_the_nests_are_read_from(tmp_path, monkeypatch):
    src = make_checkpoint(tmp_path, ["m1-a", "m1-b", "m2-a"])
    meta = json.loads((src / "checkpoint.json").read_text())
    cfg = {"labs": 3, "start_inventory": {}, "hand_craft_limit": 25.0}
    (src / "checkpoint.json").write_text(json.dumps({**meta, "config": cfg}))
    seen = {}
    monkeypatch.setattr(speedrun, "compile_furthest", lambda *a: (mission(), "M3", None))
    monkeypatch.setattr(speedrun, "read_nests", lambda save, *a: seen.update(save=save) or [])
    monkeypatch.setattr(speedrun.SimMap, "from_oracle", staticmethod(lambda db: None))
    args = speedrun.argparse.Namespace(
        from_checkpoint=str(src), through="M5", enemies_from="/runs/dead/_autosave3.zip"
    )
    speedrun.seed_from_checkpoint(args, tmp_path / "run-2", None, lambda *_: None)
    assert seen["save"] == Path("/runs/dead/_autosave3.zip")


def test_a_fatal_stop_says_how_to_start_again(tmp_path):
    from live.rig import LiveRig
    from live.supervisor import Outcome

    clean = Outcome(mission="t", total_steps=1)
    assert speedrun.fatal_advice(clean, tmp_path) is None
    dead = Outcome(mission="t", total_steps=1, fatal=True, stop_reason="the character is dead")
    advice = speedrun.fatal_advice(dead, tmp_path)
    assert "the character is dead" in advice and "--enemies-from" in advice
    assert str(tmp_path / "game" / "saves") in advice
    assert LiveRig(tmp_path, display=":199").nests == []  # a rig knows no nests until told


def test_read_nests_merges_the_saves_nests_with_the_maps(tmp_path, monkeypatch):
    from live import oracle

    known = [{"name": "biter-spawner", "x": -163.5, "y": -137.5}]
    fresh = [
        {"name": "biter-spawner", "x": -163.5, "y": -137.5},
        {"name": "small-worm-turret", "x": -181.05, "y": 164.48},
    ]
    monkeypatch.setattr(oracle, "dump_progress", lambda save, workdir: {"nests": fresh})
    said = []
    got = speedrun.read_nests(tmp_path / "a.zip", tmp_path / "w", known, said.append)
    assert got == [known[0], fresh[1]]
    assert "2 in a.zip, 2 known in all" in said[0]


def test_read_nests_keeps_the_maps_nests_when_the_save_cannot_be_read(tmp_path, monkeypatch):
    from live import oracle

    def boom(save, workdir):
        raise RuntimeError("no server")

    monkeypatch.setattr(oracle, "dump_progress", boom)
    said = []
    known = [{"name": "biter-spawner", "x": 1.0, "y": 2.0}]
    assert speedrun.read_nests(tmp_path / "a.zip", tmp_path / "w", known, said.append) == known
    assert speedrun.read_nests(tmp_path / "a.zip", tmp_path / "w", None, said.append) == []
    assert "could not read the enemy nests" in said[0] and "no server" in said[0]


def test_from_checkpoint_is_only_for_the_run_command(capsys):
    with pytest.raises(SystemExit):
        speedrun.main(["sim", "--from-checkpoint", "/nowhere"])
    assert "only for the run command" in capsys.readouterr().err


def test_chained_observers_each_see_every_event():
    seen = []
    obs = speedrun.chain_observers(
        None, lambda e, s, r=None: seen.append(("a", e)), lambda e, s, r=None: seen.append(("b", e))
    )
    obs("milestone", None)
    assert seen == [("a", "milestone"), ("b", "milestone")]


def test_compile_config_round_trips_what_a_run_sets():
    cfg = speedrun.co.Config(labs=5, start_inventory={"wood": 2}, hand_craft_limit=None)
    assert speedrun.compile_config(cfg) == {
        "labs": 5,
        "start_inventory": {"wood": 2},
        "hand_craft_limit": None,
    }
