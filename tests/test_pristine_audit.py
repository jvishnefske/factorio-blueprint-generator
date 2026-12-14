"""Deterministic tests for ``live/pristine_audit.py`` using real run fixtures."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from live.pristine_audit import (  # noqa: E402
    FAIL,
    INFO,
    audit_run_dir,
    has_failures,
    inspect_save_zip,
    read_achievements_dat,
)

FIXTURES = REPO_ROOT / "tests" / "data" / "pristine_audit"
PRISTINE_RUN = FIXTURES / "pristine_run"
FAST_RUN = FIXTURES / "fast_run"
FAST_EARLY_SAVE = FIXTURES / "fast_early_autosave.zip"
ORACLE_COPY_SAVE = FIXTURES / "oracle_copy_save.zip"


def _copy_fixture(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def test_all_fixtures_stay_under_50kb() -> None:
    files = [p for p in FIXTURES.rglob("*") if p.is_file()]
    assert files, "no fixture files found"
    for path in files:
        assert path.stat().st_size < 50_000, f"{path} exceeds 50 KB ({path.stat().st_size} B)"


def test_pristine_run_fixture_is_clean_and_ignores_oracle_subdir() -> None:
    # Fixture includes a real oracle/server-stdout.log with [COMMAND] markers;
    # the audit must ignore oracle copies and report zero findings.
    assert (PRISTINE_RUN / "oracle" / "server-stdout.log").is_file()
    assert audit_run_dir(PRISTINE_RUN) == []
    assert audit_run_dir(PRISTINE_RUN / "game") == []


def test_pristine_save_and_achievements_parsers() -> None:
    ev = inspect_save_zip(PRISTINE_RUN / "game" / "saves" / "_autosave2.zip")
    assert ev is not None
    assert ev.command_ran == 0
    assert ev.first_command_tick == 0xFFFFFFFFFFFFFFFF
    assert ev.command_ran_count == 0
    assert ev.warn_count == 0
    assert ev.tried_count == 0
    assert ev.game_speed == 1.0
    assert ev.manual_builds == 17
    assert ev.handcrafted_items == 112

    ach = read_achievements_dat(PRISTINE_RUN / "game" / "achievements.dat")
    assert ach is not None
    assert ach.steam_power == 1
    assert ach.automated_construction_manual == 17
    assert ach.research_with_automation == 1
    assert ach.mass_production_1 == 10.0
    assert ach.iron_throne_1 == 405.0
    assert not ach.all_known_and_zero()


def test_fast_run_fixture_reports_informational_fast_commands_expected() -> None:
    findings = audit_run_dir(FAST_RUN)
    assert findings
    assert not has_failures(findings)
    assert all(f.severity == INFO for f in findings)

    expected = [f for f in findings if f.signal == "fast_mode_expected"]
    assert len(expected) == 1
    assert "fast, commands expected" in expected[0].detail

    signals = {f.signal for f in findings}
    assert signals == {
        "fast_mode_expected",
        "report_fast_fields",
        "report_effective_ups",
        "journal_speed_ratio",
        "run_log_fast_mode",
        "player_data_console_history",
        "save_command_ran_flag",
        "save_console_history",
        "save_game_speed",
        "save_achievement_trackers_zero",
        "achievements_dat_zero",
    }

    # Confirm the blind spot: GUI game logs contain no COMMAND_MARKERS.
    assert "game_log_command_marker" not in signals

    # Spot-check exact extracted evidence from run-20261212-202530.
    by_signal = {f.signal: f for f in findings}
    assert "/c game.speed=10" in by_signal["player_data_console_history"].detail
    assert "first_command_tick=2393" in by_signal["save_command_ran_flag"].detail
    assert "command-ran=47" in by_signal["save_console_history"].detail
    assert "game.speed=10" in by_signal["save_console_history"].detail
    assert "game.speed=10" in by_signal["save_game_speed"].detail


def test_fast_run_claiming_pristine_fails_every_signal(tmp_path: Path) -> None:
    run = _copy_fixture(FAST_RUN, tmp_path / "lying-run")
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["pristine"] = True
    report_path.write_text(json.dumps(report), encoding="utf-8")

    findings = audit_run_dir(run)
    assert has_failures(findings)
    assert all(f.severity == FAIL for f in findings)
    assert not any(f.signal == "fast_mode_expected" for f in findings)
    report_findings = [f for f in findings if f.signal == "report_fast_fields"]
    assert report_findings and "claims pristine=True" in report_findings[0].detail


def test_fast_run_with_metadata_stripped_still_fails_physical_signals(tmp_path: Path) -> None:
    run = _copy_fixture(FAST_RUN, tmp_path / "stripped-run")
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["fast"] = None
    report["pristine"] = True
    report.pop("fast_mode", None)
    report["argv"] = ["live/speedrun.py", "--through", "M3"]
    report["clock"] = {"speed": 1.0}
    report_path.write_text(json.dumps(report), encoding="utf-8")
    (run / "run.log").unlink()

    findings = audit_run_dir(run)
    assert has_failures(findings)
    assert all(f.severity == FAIL for f in findings)
    signals = {f.signal for f in findings}
    assert signals == {
        "report_effective_ups",
        "journal_speed_ratio",
        "player_data_console_history",
        "save_command_ran_flag",
        "save_console_history",
        "save_game_speed",
        "save_achievement_trackers_zero",
        "achievements_dat_zero",
    }


def test_bare_fast_game_workdir_fails_without_fast_declaration() -> None:
    findings = audit_run_dir(FAST_RUN / "game")
    assert has_failures(findings)
    assert all(f.severity == FAIL for f in findings)
    assert {f.signal for f in findings} == {
        "player_data_console_history",
        "save_command_ran_flag",
        "save_console_history",
        "save_game_speed",
    }


def test_individual_signal_player_data_console_history(tmp_path: Path) -> None:
    run = _copy_fixture(PRISTINE_RUN, tmp_path / "pd-taint")
    shutil.copy2(FAST_RUN / "game" / "player-data.json", run / "game" / "player-data.json")
    findings = audit_run_dir(run)
    assert [f.signal for f in findings] == ["player_data_console_history"]
    assert findings[0].severity == FAIL


def test_individual_signal_early_fast_save_warning_and_tried_markers(tmp_path: Path) -> None:
    run = _copy_fixture(PRISTINE_RUN, tmp_path / "early-save-taint")
    (run / "game" / "saves" / "_autosave2.zip").unlink()
    shutil.copy2(FAST_EARLY_SAVE, run / "game" / "saves" / "_autosave1.zip")

    findings = audit_run_dir(run)
    assert all(f.severity == FAIL for f in findings)
    by_signal = {f.signal: f for f in findings}
    assert set(by_signal) == {
        "save_command_ran_flag",
        "save_console_history",
        "save_game_speed",
        "save_achievement_trackers_zero",
    }
    assert "first_command_tick=2332" in by_signal["save_command_ran_flag"].detail
    assert "command-will-disable-achievements=1" in by_signal["save_console_history"].detail
    assert "player-tried-using-command=1" in by_signal["save_console_history"].detail


def test_headless_oracle_save_caught_even_at_speed_one_with_zero_players(tmp_path: Path) -> None:
    wd = tmp_path / "bare-wd"
    (wd / "saves").mkdir(parents=True)
    shutil.copy2(ORACLE_COPY_SAVE, wd / "saves" / "oracle-copy.zip")

    findings = audit_run_dir(wd)
    assert [f.signal for f in findings] == ["save_command_ran_flag"]
    assert findings[0].severity == FAIL
    assert "command_ran=1" in findings[0].detail
    assert "first_command_tick=14" in findings[0].detail


def test_individual_signal_achievements_dat_zero_and_zero_step_guard(tmp_path: Path) -> None:
    run = _copy_fixture(PRISTINE_RUN, tmp_path / "ach-taint")
    shutil.copy2(FAST_RUN / "game" / "achievements.dat", run / "game" / "achievements.dat")
    findings = audit_run_dir(run)
    assert [f.signal for f in findings] == ["achievements_dat_zero"]
    assert findings[0].severity == FAIL

    # A 0-step pristine run has not triggered any achievements yet and must not false-positive.
    early = tmp_path / "zero-step"
    (early / "game").mkdir(parents=True)
    shutil.copy2(FAST_RUN / "game" / "achievements.dat", early / "game" / "achievements.dat")
    (early / "report.json").write_text(
        json.dumps({"verified_steps": 0, "milestones_reached": [], "fast": None, "pristine": True}),
        encoding="utf-8",
    )
    assert audit_run_dir(early) == []


def test_individual_signal_journal_speed_ratio(tmp_path: Path) -> None:
    run = _copy_fixture(PRISTINE_RUN, tmp_path / "journal-taint")
    shutil.copy2(FAST_RUN / "journal.jsonl", run / "journal.jsonl")
    findings = audit_run_dir(run)
    assert [f.signal for f in findings] == ["journal_speed_ratio"]
    assert findings[0].severity == FAIL


def test_individual_signal_report_effective_ups(tmp_path: Path) -> None:
    run = _copy_fixture(PRISTINE_RUN, tmp_path / "ups-taint")
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["wall_seconds"] = 100.0
    report["game_ticks"] = 50000
    report_path.write_text(json.dumps(report), encoding="utf-8")

    findings = audit_run_dir(run)
    assert [f.signal for f in findings] == ["report_effective_ups"]
    assert findings[0].severity == FAIL


def test_individual_signal_run_log_fast_mode_and_aborted_fast_run(tmp_path: Path) -> None:
    # Claiming pristine + fast run.log -> FAIL
    run = _copy_fixture(PRISTINE_RUN, tmp_path / "runlog-taint")
    shutil.copy2(FAST_RUN / "run.log", run / "run.log")
    findings = audit_run_dir(run)
    assert [f.signal for f in findings] == ["run_log_fast_mode"]
    assert findings[0].severity == FAIL

    # Aborted fast run without report.json -> INFO ("fast, commands expected")
    aborted = tmp_path / "aborted-fast"
    aborted.mkdir()
    shutil.copy2(FAST_RUN / "run.log", aborted / "run.log")
    aborted_findings = audit_run_dir(aborted)
    assert not has_failures(aborted_findings)
    assert {f.signal for f in aborted_findings} == {"fast_mode_expected", "run_log_fast_mode"}
    assert any("fast, commands expected" in f.detail for f in aborted_findings)


def test_headless_server_stdout_log_marker_and_extra_mods(tmp_path: Path) -> None:
    # Bare oracle-style write-dir with server-stdout.log -> FAIL with "console command"
    wd = tmp_path / "headless-wd"
    wd.mkdir()
    shutil.copy2(PRISTINE_RUN / "oracle" / "server-stdout.log", wd / "server-stdout.log")
    findings = audit_run_dir(wd)
    assert findings
    assert all(f.severity == FAIL for f in findings)
    assert all(f.signal == "game_log_command_marker" for f in findings)
    assert any("console command" in f.detail for f in findings)

    # Extra mod fails even on a declared fast run.
    fast_modded = _copy_fixture(FAST_RUN, tmp_path / "fast-modded")
    (fast_modded / "game" / "mods" / "mod-list.json").write_text(
        json.dumps(
            {
                "mods": [
                    {"name": "base", "enabled": True},
                    {"name": "cheaty-mod", "enabled": True},
                    {"name": "disabled-mod", "enabled": False},
                ]
            }
        ),
        encoding="utf-8",
    )
    mod_findings = audit_run_dir(fast_modded)
    failures = [f for f in mod_findings if f.severity == FAIL]
    assert len(failures) == 1
    assert failures[0].signal == "unexpected_mods"
    assert "cheaty-mod" in failures[0].detail
