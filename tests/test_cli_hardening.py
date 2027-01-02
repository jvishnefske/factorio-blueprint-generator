"""The CLIs validate what they are given before it reaches a file or a child process."""

from __future__ import annotations

import socket
import subprocess
from pathlib import Path

import pytest

from factorio_bot.safepath import UnsafePathError
from live import bench_planner, lab, labctl, perf, video, vncview
from live.flowvision import calibrate_px_per_tile
from live.walkmodel import WalkModel

# -- bench_planner: the child's argv is rebuilt from validated parts -------------


@pytest.mark.parametrize(("given", "want"), [("M1", "M1"), (" M10 ", "M10"), ("M05", "M5")])
def test_milestone_arg_accepts_m1_to_m10(given, want):
    assert bench_planner.milestone_arg(given) == want


@pytest.mark.parametrize("bad", ["M0", "M11", "m3", "--report=/etc/x", "M3 --fast", ""])
def test_milestone_arg_refuses_the_rest(bad):
    with pytest.raises(ValueError, match="milestone"):
        bench_planner.milestone_arg(bad)


def test_ore_arg_keeps_only_model_resources_and_integers():
    assert bench_planner.ore_arg("iron-ore=600, coal = 900") == "iron-ore=600,coal=900"
    with pytest.raises(ValueError, match="not one of"):
        bench_planner.ore_arg("gold-ore=5")
    for bad in ("iron-ore=-1", "iron-ore=6e2", "--ore=1", "iron-ore=600,"):
        with pytest.raises(ValueError):
            bench_planner.ore_arg(bad)


def test_sim_command_refuses_an_unknown_planner(tmp_path):
    with pytest.raises(ValueError, match="planner"):
        bench_planner.sim_command("--evil", "M3", None)


def test_sim_command_reports_to_a_bare_file_name():
    cmd = bench_planner.sim_command(
        bench_planner.PLANNERS[0], " M3 ", "iron-ore=600", calibrated=True
    )
    report = cmd[cmd.index("--report") + 1]
    assert report == f"{bench_planner.PLANNERS[0]}.json"
    assert "/" not in report
    assert cmd[cmd.index("--through") + 1] == "M3"
    assert cmd[-1] == "--calibrated"


def test_bench_planner_runs_each_sim_in_the_output_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []

    class Done:
        returncode = 1

        def wait(self):
            return 1

    def popen(cmd, **kw):
        seen.append((cmd, kw["cwd"]))
        return Done()

    monkeypatch.setattr(bench_planner.subprocess, "Popen", popen)
    assert bench_planner.main(["--out", "o", "--through", "M3"]) == 0
    out = (tmp_path / "o").resolve()
    assert [cwd for _, cwd in seen] == [out] * len(bench_planner.PLANNERS)
    assert [c[c.index("--report") + 1] for c, _ in seen] == [
        f"{p}.json" for p in bench_planner.PLANNERS
    ]
    assert "no report" in (out / "table.md").read_text()


def test_bench_planner_refuses_an_out_dir_outside_the_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench_planner.subprocess, "Popen", lambda *a, **k: pytest.fail("ran"))
    with pytest.raises(UnsafePathError):
        bench_planner.main(["--out", "../outside"])
    with pytest.raises(ValueError, match="milestone"):
        bench_planner.main(["--out", "o", "--through", "M99"])


# -- lab: Factorio's argv holds only paths lab.create_save built ---------------


def test_create_save_stages_the_new_map_outside_the_run_dir(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        staged = Path(cmd[cmd.index("--create") + 1])
        staged.write_bytes(b"PK save")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(lab.subprocess, "run", fake_run)
    rundir = tmp_path / "run"
    save = lab.create_save(rundir)
    assert save == rundir / "saves" / f"bench-{lab.SEED}.zip"
    assert save.read_bytes() == b"PK save"
    staged = [Path(a) for a in seen["cmd"][1:] if a.startswith("/")]
    assert staged
    assert not any(rundir in p.parents for p in staged)
    assert all(not p.exists() for p in staged)  # the staging dir is gone
    assert lab.create_save(rundir) == save  # an existing save is reused, not recreated


def test_create_save_reports_a_failed_create(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lab.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "no", "")
    )
    with pytest.raises(RuntimeError, match="--create failed"):
        lab.create_save(tmp_path / "run")
    assert not (tmp_path / "run" / "saves" / f"bench-{lab.SEED}.zip").exists()


def test_lab_main_refuses_a_run_dir_outside_the_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lab, "serve", lambda rundir: pytest.fail("served"))
    with pytest.raises(UnsafePathError):
        lab.main(["lab.py", "/"])


def test_lab_main_serves_the_resolved_run_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(lab, "serve", seen.append)
    lab.main(["lab.py", "lab-run"])
    assert seen == [tmp_path.resolve() / "lab-run"]


# -- labctl: only a local lab socket is ever dialled --------------------------


def test_labctl_dials_only_a_unix_socket_inside_the_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plain.txt").write_text("not a socket")
    with pytest.raises(ValueError, match="not a UNIX socket"):
        labctl.lab_socket("plain.txt")
    with pytest.raises(UnsafePathError):
        labctl.lab_socket("../elsewhere.sock")
    with pytest.raises(UnsafePathError):
        labctl.run("/run/other.sock", "print(1)")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind("lab.sock")
        assert labctl.lab_socket("lab.sock") == str(tmp_path.resolve() / "lab.sock")
    finally:
        sock.close()


# -- perf: the checkout is git's cwd, never an argv element -------------------


def test_perf_git_runs_in_the_checkout_with_a_fixed_argv(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, cwd=kw.get("cwd"))
        return subprocess.CompletedProcess(cmd, 0, "abc\n", "")

    monkeypatch.setattr(perf.subprocess, "run", fake_run)
    assert perf._git("rev-parse", "HEAD", repo=tmp_path) == "abc"
    assert seen == {"cmd": ["git", "rev-parse", "HEAD"], "cwd": tmp_path}


def test_perf_main_refuses_paths_outside_the_roots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(UnsafePathError):
        perf.main([str(tmp_path / "runs"), "out", "--repo", "/"])


# -- video capture: every file it is handed is confined -----------------------


def test_video_capture_refuses_files_outside_the_roots(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FBOT_VIDEOS", str(tmp_path / "videos"))
    monkeypatch.setattr(video, "capture", lambda *a, **k: pytest.fail("captured"))
    # a refusal the run's log can quote (exit 2, one line), not a traceback
    assert video.main(["capture", "--fb", "fb", "--out", "o.mp4", "--stats", "/etc/x.json"]) == 2
    err = capsys.readouterr().err
    assert "refusing to capture" in err and "/etc/x.json" in err


def test_video_capture_accepts_the_video_root(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    vids = tmp_path / "videos"
    vids.mkdir()
    monkeypatch.setenv("FBOT_VIDEOS", str(vids))
    seen = {}
    monkeypatch.setattr(video, "capture", lambda *a, **k: seen.update(a=a) or 0)
    assert video.main(["capture", "--fb", "fb", "--out", str(vids / "r" / "run.mp4")]) == 0
    assert seen["a"][1] == vids.resolve() / "r" / "run.mp4"


def test_the_capture_process_finds_the_checkout_on_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    assert video.capture_env()["PYTHONPATH"].split(":")[:2] == [str(video.ROOT), "/somewhere"]
    monkeypatch.delenv("PYTHONPATH")
    assert video.capture_env()["PYTHONPATH"] == str(video.ROOT)


# -- vncview: the display reaching x11vnc is canonical ------------------------


def test_attach_vnc_refuses_a_bad_display_or_port(monkeypatch):
    monkeypatch.setattr(vncview.subprocess, "Popen", lambda *a, **k: pytest.fail("started"))
    with pytest.raises(ValueError, match="not a local X display"):
        vncview.attach_vnc("-rfbauth /etc/passwd", 5999)
    with pytest.raises(ValueError, match="outside"):
        vncview.attach_vnc(":96", 80)


# -- float comparisons --------------------------------------------------------


def test_flowvision_zero_deltas_are_detected_exactly():
    with pytest.raises(ValueError, match="all zero"):
        calibrate_px_per_tile([(1.0, 2.0)], [(0.0, -0.0)])
    assert calibrate_px_per_tile([(-3.2, 0.0)], [(0.1, 0.0)]) == pytest.approx(32.0)


def test_walkmodel_treats_a_near_unit_modifier_as_unit():
    dump = {
        "utility-constants": {"default": {"default_collision_masks": {}}},
        "tile": {
            "a": {"walking_speed_modifier": 1.0000000000000002},
            "b": {"walking_speed_modifier": 1.3},
            "c": {},
        },
        "character": {
            "character": {
                "collision_mask": {"layers": {"player": True}},
                "collision_box": [[-0.2, -0.2], [0.2, 0.2]],
                "running_speed": 0.15,
            }
        },
    }
    model = WalkModel.extract(dump, build="test")
    assert model.tile_speed_modifier("a") == pytest.approx(1.0)
    assert model.tile_speed_modifier("b") == pytest.approx(1.3)
    assert model.tile_speed_modifier("c") == pytest.approx(1.0)
