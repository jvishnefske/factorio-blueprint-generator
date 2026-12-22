"""The orchestrator's shared contract: job specs/config, checkpoint dirs, protocol files."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from live.orch import ckpt
from live.orch import protocol as P
from live.orch import spec as S

# -- spec ----------------------------------------------------------------------


def rollout(**kw):
    return {"kind": "rollout", "entry": "m:f", **kw}


def test_validate_defaults_and_copy():
    src = rollout()
    out = S.validate(src)
    assert out is not src and "priority" not in src
    assert out["priority"] == S.DEFAULT_PRIORITY
    assert out["max_preemptions"] == S.DEFAULT_MAX_PREEMPTIONS
    assert out["budget"] == {} and out["args"] == {} and out["seed"] == 424242


@pytest.mark.parametrize(
    "spec, match",
    [
        ([], "JSON object"),
        ({"kind": "live"}, "reserved"),
        ({"kind": "nope"}, "kind must be"),
        (rollout(priority=10), "priority"),
        (rollout(priority=True), "priority"),
        (rollout(max_preemptions=-1), "max_preemptions"),
        (rollout(budget={"steps": 1}), "budget is"),
        (rollout(budget=[1]), "budget is"),
        (rollout(budget={"ticks": 0}), "budget.ticks"),
        (rollout(checkpoint_every_ticks=0), "checkpoint_every_ticks"),
        (rollout(seed="x"), "seed"),
        ({"kind": "rollout", "entry": "nocolon"}, "entry"),
        (rollout(args=[1]), "args"),
        ({"kind": "mission"}, "exactly one"),
        ({"kind": "mission", "mission": "/x", "compile": {"through": "M1"}}, "exactly one"),
        ({"kind": "mission", "mission": "/nonexistent/m.json"}, "no mission file"),
        ({"kind": "trace", "compile": {}}, "exactly one"),
        ({"kind": "trace", "compile": {"oracle": "x"}}, "compile needs"),
        (rollout(start_from="/nonexistent/cp"), "not a checkpoint"),
    ],
)
def test_validate_rejects(spec, match):
    with pytest.raises(S.SpecError, match=match):
        S.validate(spec)


def test_validate_mission_paths(tmp_path):
    m = tmp_path / "m.json"
    m.write_text("{}")
    out = S.validate({"kind": "mission", "mission": str(m), "through": "M2"})
    assert out["mission"] == str(m.resolve())
    comp = {"kind": "trace", "compile": {"through": "M3"}, "milestones": ["M1"]}
    assert S.validate(comp)["milestones"] == ["M1"]
    with pytest.raises(S.SpecError, match="not both"):
        S.validate({**comp, "through": "M2"})
    with pytest.raises(S.SpecError, match="list of milestone"):
        S.validate({**comp, "milestones": [1]})
    cp = tmp_path / "cp"
    cp.mkdir()
    (cp / ckpt.MANIFEST).write_text("{}")
    assert S.validate(rollout(start_from=str(cp)))["start_from"] == str(cp.resolve())


def test_config_load(tmp_path):
    cfg = S.Config.load(tmp_path)
    assert cfg.slots == S.default_slots() >= 1
    (tmp_path / "config.json").write_text(json.dumps({"slots": 3, "keep_checkpoints": 5}))
    cfg = S.Config.load(tmp_path, keep_checkpoints=None, aging_seconds=10)
    assert (cfg.slots, cfg.keep_checkpoints, cfg.aging_seconds) == (3, 5, 10)
    assert cfg.as_dict()["slots"] == 3
    with pytest.raises(S.SpecError, match="slots"):
        S.Config.load(tmp_path, slots=0)
    (tmp_path / "config.json").write_text(json.dumps({"bogus": 1}))
    with pytest.raises(S.SpecError, match="unknown keys"):
        S.Config.load(tmp_path)


def test_orch_root(monkeypatch, tmp_path):
    monkeypatch.setenv("FBOT_ORCH_ROOT", str(tmp_path))
    assert S.orch_root() == tmp_path.resolve()
    monkeypatch.delenv("FBOT_ORCH_ROOT")
    monkeypatch.setenv("FBOT_HEADLESS_ROOT", str(tmp_path / "hb"))
    from live.headless_server import default_root

    assert S.orch_root() == default_root() / "orch"


# -- ckpt ----------------------------------------------------------------------


@pytest.fixture
def save(tmp_path):
    path = tmp_path / "save.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("level.dat", b"x" * 100)
    return path


def write(root, save, tick, reason="periodic", **kw):
    return ckpt.write(
        root,
        tick=tick,
        reason=reason,
        save=save,
        journal=kw.pop("journal", None),
        mission=kw.pop("mission", None),
        backend={"tick": tick},
        meta={"job_id": 1, **kw},
        run_id=4,
    )


def test_write_load_roundtrip(tmp_path, save):
    journal = tmp_path / "j.jsonl"
    journal.write_text('{"step": 1}\n')
    mission = tmp_path / "m.json"
    mission.write_text("{}")
    root = tmp_path / "job" / "checkpoints"
    path, sha = write(root, save, 120, journal=journal, mission=mission, milestone="M1")
    assert path.name == "0000000120-periodic-r4"
    m = ckpt.load(path)
    assert m["tick"] == 120 and m["milestone"] == "M1" and m["manifest_sha256"] == sha
    assert m["mission_sha256"] == ckpt.sha256_file(mission)
    assert (path / ckpt.JOURNAL).read_text() == '{"step": 1}\n'
    # a second checkpoint on the same tick (two milestones ending together) gets a suffix
    again, _ = write(root, save, 120)
    third, _ = write(root, save, 120)
    assert again.name == "0000000120-periodic-r4-2" and third.name.endswith("-r4-3")
    assert [m["path"] for m in ckpt.scan(root.parent)][:1] == [str(path)]
    with pytest.raises(ckpt.CheckpointError, match="unknown checkpoint reason"):
        write(root, save, 130, reason="whim")
    assert ckpt.checkpoint_name(5, "final", None) == "0000000005-final-r0"


def test_write_cleans_up_on_failure(tmp_path, save, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(ckpt.shutil, "copyfile", boom)
    root = tmp_path / "cps"
    with pytest.raises(OSError):
        write(root, save, 1)
    assert list(root.iterdir()) == []


def test_load_detects_damage(tmp_path, save):
    root = tmp_path / "cps"
    path, _ = write(root, save, 10)
    with pytest.raises(ckpt.CheckpointError, match="no manifest"):
        ckpt.load(tmp_path)
    (path / ckpt.BACKEND).write_text("tampered")
    with pytest.raises(ckpt.CheckpointError, match="does not match"):
        ckpt.load(path)
    assert ckpt.load(path, verify=False)["tick"] == 10
    (path / ckpt.BACKEND).unlink()
    with pytest.raises(ckpt.CheckpointError, match="missing"):
        ckpt.load(path)
    m = json.loads((path / ckpt.MANIFEST).read_text())
    m["format"] = "other/9"
    (path / ckpt.MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ckpt.CheckpointError, match="format"):
        ckpt.load(path)


def test_load_rejects_manifest_member_traversal(tmp_path, save):
    root = tmp_path / "cps"
    path, _ = write(root, save, 10)
    m = json.loads((path / ckpt.MANIFEST).read_text())
    m["files"]["../escape.txt"] = "0" * 64
    (path / ckpt.MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ckpt.CheckpointError, match="invalid manifest member"):
        ckpt.load(path)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    link = path / "link.txt"
    link.symlink_to(outside)
    m = json.loads((path / ckpt.MANIFEST).read_text())
    del m["files"]["../escape.txt"]
    m["files"]["link.txt"] = "0" * 64
    (path / ckpt.MANIFEST).write_text(json.dumps(m))
    with pytest.raises(ckpt.CheckpointError, match="escapes checkpoint dir"):
        ckpt.load(path)


def test_verify_zip(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(ckpt.CheckpointError, match="not a zip"):
        ckpt.verify_zip(bad)
    empty = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty, "w"):
        pass
    with pytest.raises(ckpt.CheckpointError, match="empty zip"):
        ckpt.verify_zip(empty)
    crc = tmp_path / "crc.zip"
    with zipfile.ZipFile(crc, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("a", b"A" * 64)
    data = bytearray(crc.read_bytes())
    i = data.find(b"A" * 64)
    data[i] = ord("B")
    crc.write_bytes(bytes(data))
    with pytest.raises(ckpt.CheckpointError, match="CRC"):
        ckpt.verify_zip(crc)


def test_scan_newest_valid_delete(tmp_path, save):
    job = tmp_path / "job"
    assert ckpt.scan(job) == [] and ckpt.newest_valid(job) is None
    root = job / "checkpoints"
    p1, _ = write(root, save, 100)
    p2, _ = write(root, save, 200)
    p3, _ = write(root, save, 300)
    (root / ".tmp-half-written").mkdir()
    (root / "no-manifest").mkdir()
    junk = root / "junk"
    junk.mkdir()
    (junk / ckpt.MANIFEST).write_text("{not json")
    assert [m["tick"] for m in ckpt.scan(job)] == [100, 200, 300]
    (p3 / ckpt.SAVE).write_bytes(b"broken")
    assert ckpt.newest_valid(job)["tick"] == 200
    ckpt.delete(p2)
    assert not p2.exists()
    assert ckpt.newest_valid(job)["tick"] == 100
    ckpt.delete(p1)
    assert ckpt.newest_valid(job) is None


def test_select_for_deletion():
    cps = [
        {"tick": t, "reason": r}
        for t, r in [(100, "periodic"), (150, "milestone"), (200, "periodic"), (300, "preempt")]
    ]
    assert [c["tick"] for c in ckpt.select_for_deletion(cps, 2)] == [100]
    assert [c["tick"] for c in ckpt.select_for_deletion(cps, 0)] == [100, 200, 300]
    assert ckpt.select_for_deletion(cps, 10) == []


# -- protocol --------------------------------------------------------------------


def test_events_roundtrip_and_half_lines(tmp_path):
    reader = P.EventReader(tmp_path / P.EVENTS)
    assert reader.read() == []
    P.append_event(tmp_path, "started", pid=1)
    with (tmp_path / P.EVENTS).open("a") as fh:
        fh.write("{garbage}\n\n")
        fh.write('{"ev": "progress", "tick"')  # half written
    evs = reader.read()
    assert evs[0]["ev"] == "started" and evs[0]["pid"] == 1
    assert evs[1]["ev"] == "log" and "unparsable" in evs[1]["msg"]
    assert len(evs) == 2
    assert reader.read() == []
    with (tmp_path / P.EVENTS).open("a") as fh:
        fh.write(": 7}\n")
    assert reader.read() == [{"ev": "progress", "tick": 7}]


def test_read_exit(tmp_path):
    assert P.read_exit(tmp_path) is None
    (tmp_path / P.EXIT).write_text("{half")
    assert P.read_exit(tmp_path) is None
    P.write_json_atomic(tmp_path / P.EXIT, {"outcome": "exploded"})
    assert P.read_exit(tmp_path) is None
    P.write_json_atomic(tmp_path / P.EXIT, {"outcome": "done", "tick": 3})
    assert P.read_exit(tmp_path) == {"outcome": "done", "tick": 3}
    assert [p.name for p in Path(tmp_path).iterdir()] == [P.EXIT]
