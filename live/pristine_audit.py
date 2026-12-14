"""Forensic pristine-run audit for Factorio 2.0.77 run directories.

``live/oracle.py:assert_pristine`` only scans ``*.log`` files for headless-server
command markers and checks ``mods/mod-list.json``. Because the Factorio GUI
client does not echo ``/c`` commands to ``factorio-current.log`` or stdout,
``assert_pristine`` passed ``--fast 10`` runs that had typed dozens of console
commands into the game window.

This module inspects every empirically verified signal in a run directory
(see ``docs/pristine-audit.md``):

- ``game/player-data.json`` (``console-history``)
- Live save archives (``game/saves/*.zip``, ``resume-start.zip``,
  ``game-save.zip``): ``level.dat*`` map ``command_ran`` flag and
  ``first_command_tick``, player console history ``LocalisedString`` entries,
  saved ``game.speed``, and per-save achievement trackers
- ``game/achievements.dat`` (all tracked achievements remaining zero despite
  verified gameplay progress)
- ``report.json`` (explicit fast/pristine fields and derived effective UPS)
- ``journal.jsonl`` (per-step game-clock ``duration`` vs wall-clock ``t`` delta)
- Top-level ``run*.log`` / ``*.stdout`` bot logs (``FAST MODE:``, ``[fast]``)
- ``game/*.log`` headless command markers and ``game/mods/mod-list.json``

Oracle subdirectories (``oracle/``, ``game/oracle-progress/``) are excluded
because oracle dumps intentionally inject ``/c`` into isolated save copies.
"""

from __future__ import annotations

import json
import math
import struct
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Severity = Literal["info", "fail"]
INFO: Severity = "info"
FAIL: Severity = "fail"

ALLOWED_MODS: frozenset[str] = frozenset({"base", "space-age", "quality", "elevated-rails"})

COMMAND_MARKERS: tuple[str, ...] = (
    "[COMMAND]",
    "tried using the command",
    "Using Lua console commands will disable achievements",
)

RUN_LOG_FAST_MARKERS: tuple[str, ...] = (
    "[speedrun] FAST MODE:",
    "[fast] ",
    "[speedrun] fast mode: not pristine",
    "resumed from a non-pristine checkpoint",
)

# Factorio 2.0.77 level.dat* binary anchors verified across 105 real saves.
_ANCHOR_PF = b"\xff" * 16 + b"PF\x00\x00\x00\x00\x00\x00"
_ANCHOR_SPEED_PRE = b"\x04base\x092.0.0.lua\x00"
_ANCHOR_SPEED_POST = b"\x07\x00\x00\x00!construct-with-robots-achievement"
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF

_SAVE_MARKER_COMMAND_RAN = b"\x01\x0bcommand-ran"
_SAVE_MARKER_WARN = b"\x01!command-will-disable-achievements"
_SAVE_MARKER_TRIED = b"\x01\x1aplayer-tried-using-command"

# Thresholds derived from 27 real runs (pristine eff_ups: 58.1-59.9, journal max: 1.03;
# fast eff_ups: 365.2-583.2, journal median: 7.96-9.91).
_MAX_PRISTINE_UPS = 65.0
_MIN_REPORT_WALL_S = 5.0
_MIN_REPORT_TICKS = 300
_MIN_JOURNAL_DT_S = 0.2
_MIN_JOURNAL_DUR_S = 0.5
_MAX_PRISTINE_JOURNAL_RATIO = 1.5
_MIN_STEPS_FOR_ACHIEVEMENT_CHECK = 5


@dataclass(frozen=True)
class Finding:
    """One piece of audit evidence discovered in a run directory."""

    severity: Severity
    source: str
    signal: str
    detail: str


@dataclass(frozen=True)
class SaveEvidence:
    """Signals extracted from the tail of a Factorio 2.0.77 save zip."""

    command_ran: int | None = None
    first_command_tick: int | None = None
    command_ran_count: int = 0
    warn_count: int = 0
    tried_count: int = 0
    sample_commands: tuple[str, ...] = ()
    game_speed: float | None = None
    manual_builds: int | None = None
    handcrafted_items: int | None = None


@dataclass(frozen=True)
class AchievementsSummary:
    """Tracked progress parsed from ``game/achievements.dat``."""

    steam_power: int | None = None
    automated_construction_robots: int | None = None
    automated_construction_manual: int | None = None
    research_with_automation: int | None = None
    mass_production_1: float | None = None
    iron_throne_1: float | None = None

    def all_known_and_zero(self) -> bool:
        values = (
            self.steam_power,
            self.automated_construction_robots,
            self.automated_construction_manual,
            self.research_with_automation,
            self.mass_production_1,
            self.iron_throne_1,
        )
        return all(v is not None and v == 0 for v in values)


def has_failures(findings: list[Finding]) -> bool:
    """Return True if any finding has severity ``FAIL``."""
    return any(f.severity == FAIL for f in findings)


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def _is_number_gt(value: object, threshold: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > threshold


def _load_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _argv_has_fast(report: dict[str, Any]) -> bool:
    argv = report.get("argv")
    if not isinstance(argv, list):
        return False
    return any(
        isinstance(arg, str) and (arg == "--fast" or arg.startswith("--fast=")) for arg in argv
    )


def _checkpoint_fast_info(report: dict[str, Any]) -> tuple[bool, str | None]:
    cp = report.get("from_checkpoint")
    if not isinstance(cp, dict):
        return False, None
    reasons: list[str] = []
    if _is_number_gt(cp.get("fast"), 1.0):
        reasons.append(f"from_checkpoint.fast={cp['fast']}")
    if cp.get("pristine") is False:
        reasons.append("from_checkpoint.pristine=False")
    return bool(reasons), ", ".join(reasons) if reasons else None


def _detect_fast_declaration(run_dir: Path, report: dict[str, Any] | None) -> tuple[bool, str, str]:
    """Return ``(declared_fast, source, reason)``.

    A run that explicitly sets ``pristine: true`` in ``report.json`` is always
    treated as claiming pristine (``declared_fast = False``), even if fast-mode
    fields are also present.
    """
    if report is not None:
        if report.get("pristine") is True:
            return False, "report.json", ""
        fast_val = report.get("fast")
        if _is_number_gt(fast_val, 1.0):
            return True, "report.json", f"fast={fast_val}, pristine={report.get('pristine')!r}"
        if report.get("pristine") is False:
            if isinstance(report.get("fast_mode"), dict) and report["fast_mode"]:
                return True, "report.json", "pristine=False with fast_mode metadata"
            if _argv_has_fast(report):
                return True, "report.json", "pristine=False with --fast in argv"
            cp_fast, cp_reason = _checkpoint_fast_info(report)
            if cp_fast and cp_reason:
                return True, "report.json", f"pristine=False ({cp_reason})"
        return False, "report.json", ""

    # No report.json (e.g. aborted before report write): check run*.log for the
    # explicit FAST MODE startup banner.
    for log_path in _iter_run_logs(run_dir):
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if "[speedrun] FAST MODE:" in line:
                return True, _rel(log_path, run_dir), line.strip()[:120]
    return False, "", ""


def _iter_run_logs(run_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for pattern in ("run*.log", "*.stdout"):
        paths.extend(p for p in run_dir.glob(pattern) if p.is_file())
    return sorted(set(paths))


def _extract_sample_commands(tail: bytes, limit: int = 3) -> tuple[str, ...]:
    """Extract distinct Lua command strings from serialized ``command-ran`` entries."""
    seen: list[str] = []
    pos = 0
    needle = _SAVE_MARKER_COMMAND_RAN + b"\x02\x02"
    while len(seen) < limit:
        idx = tail.find(needle, pos)
        if idx == -1:
            break
        cur = idx + len(needle)
        if cur >= len(tail):
            break
        player_len = tail[cur]
        cur += 1 + player_len
        if cur + 3 > len(tail) or tail[cur : cur + 2] != b"\x00\x02":
            pos = idx + 1
            continue
        cur += 2
        cmd_len = tail[cur]
        cur += 1
        if cur + cmd_len > len(tail):
            break
        cmd = tail[cur : cur + cmd_len].decode("utf-8", errors="replace")
        if cmd and cmd not in seen:
            seen.append(cmd)
        pos = cur + cmd_len
    return tuple(seen)


def _read_level_dat_tail(save_path: Path) -> bytes | None:
    """Decompress the last two ``level.dat*`` chunks of a Factorio save zip."""
    try:
        with zipfile.ZipFile(save_path) as zf:
            dat_members: list[tuple[int, str]] = []
            for name in zf.namelist():
                if "/level.dat" not in name or name.endswith("metadata"):
                    continue
                suffix = name.rsplit("level.dat", 1)[1]
                if suffix.isdigit():
                    dat_members.append((int(suffix), name))
            if not dat_members:
                return None
            dat_members.sort()
            chunks = [zlib.decompress(zf.read(name)) for _, name in dat_members[-2:]]
            return b"".join(chunks)
    except (OSError, zipfile.BadZipFile, zlib.error):
        return None


def inspect_save_zip(save_path: Path) -> SaveEvidence | None:
    """Extract console-command, speed, and achievement signals from one save zip."""
    tail = _read_level_dat_tail(save_path)
    if tail is None:
        return None

    p_speed_pre = tail.rfind(_ANCHOR_SPEED_PRE)
    p_speed_post = tail.rfind(_ANCHOR_SPEED_POST)
    game_speed: float | None = None
    if p_speed_pre != -1 and p_speed_post != -1:
        speed_start = p_speed_pre + len(_ANCHOR_SPEED_PRE)
        if p_speed_post - speed_start == 8:
            game_speed = struct.unpack("<d", tail[speed_start:p_speed_post])[0]

    search_end = p_speed_pre if p_speed_pre != -1 else len(tail)
    p_pf = tail.rfind(_ANCHOR_PF, 0, search_end)
    command_ran: int | None = None
    first_command_tick: int | None = None
    if p_pf != -1 and p_pf >= 11 and tail[p_pf - 10 : p_pf - 8] == b"\x00\x01":
        command_ran = tail[p_pf - 11]
        first_command_tick = struct.unpack("<Q", tail[p_pf - 8 : p_pf])[0]

    cr_count = tail.count(_SAVE_MARKER_COMMAND_RAN)
    warn_count = tail.count(_SAVE_MARKER_WARN)
    tried_count = tail.count(_SAVE_MARKER_TRIED)
    sample_commands = _extract_sample_commands(tail) if cr_count > 0 else ()

    manual_builds: int | None = None
    p_man = tail.rfind(b"\x16you-are-doing-it-right")
    if p_man != -1 and p_man + 31 <= len(tail):
        _, manual_builds = struct.unpack("<II", tail[p_man + 23 : p_man + 31])

    handcrafted_items: int | None = None
    p_hc = tail.rfind(b"\x0clazy-bastard")
    if p_hc != -1 and p_hc + 17 <= len(tail):
        (handcrafted_items,) = struct.unpack("<I", tail[p_hc + 13 : p_hc + 17])

    return SaveEvidence(
        command_ran=command_ran,
        first_command_tick=first_command_tick,
        command_ran_count=cr_count,
        warn_count=warn_count,
        tried_count=tried_count,
        sample_commands=sample_commands,
        game_speed=game_speed,
        manual_builds=manual_builds,
        handcrafted_items=handcrafted_items,
    )


def read_achievements_dat(path: Path) -> AchievementsSummary | None:
    """Parse tracked progress fields from ``game/achievements.dat``."""
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None

    steam_power: int | None = None
    needle = b"use-entity-in-energy-production-achievement\x0bsteam-power"
    p = raw.rfind(needle)
    if p != -1 and p + len(needle) + 1 <= len(raw):
        steam_power = raw[p + len(needle)]

    ac_robots: int | None = None
    ac_manual: int | None = None
    needle = b"construct-with-robots-achievement\x16automated-construction"
    p = raw.rfind(needle)
    if p != -1 and p + len(needle) + 8 <= len(raw):
        ac_robots, ac_manual = struct.unpack("<II", raw[p + len(needle) : p + len(needle) + 8])

    res_auto: int | None = None
    needle = b"research-with-science-pack-achievement\x18research-with-automation"
    p = raw.rfind(needle)
    if p != -1 and p + len(needle) + 1 <= len(raw):
        res_auto = raw[p + len(needle)]

    mp1: float | None = None
    needle = b"produce-achievement\x11mass-production-1"
    p = raw.rfind(needle)
    if p != -1 and p + len(needle) + 8 <= len(raw):
        (mp1,) = struct.unpack("<d", raw[p + len(needle) : p + len(needle) + 8])

    it1: float | None = None
    needle = b"produce-per-hour-achievement\x0diron-throne-1"
    p = raw.rfind(needle)
    if p != -1 and p + len(needle) + 8 <= len(raw):
        (it1,) = struct.unpack("<d", raw[p + len(needle) : p + len(needle) + 8])

    return AchievementsSummary(
        steam_power=steam_power,
        automated_construction_robots=ac_robots,
        automated_construction_manual=ac_manual,
        research_with_automation=res_auto,
        mass_production_1=mp1,
        iron_throne_1=it1,
    )


def _audit_report(report: dict[str, Any], expected_sev: Severity, findings: list[Finding]) -> None:
    parts: list[str] = []
    if _is_number_gt(report.get("fast"), 1.0):
        parts.append(f"fast={report['fast']}")
    if report.get("pristine") is False:
        parts.append("pristine=False")
    fm = report.get("fast_mode")
    if isinstance(fm, dict) and fm:
        cmds = fm.get("commands_sent")
        cmd_str = fm.get("command")
        parts.append(f"fast_mode(command={cmd_str!r}, commands_sent={cmds})")
    if _argv_has_fast(report):
        parts.append("--fast in argv")
    clock = report.get("clock")
    if isinstance(clock, dict) and _is_number_gt(clock.get("speed"), 1.05):
        parts.append(f"clock.speed={clock['speed']}")
    cp_fast, cp_reason = _checkpoint_fast_info(report)
    if cp_fast and cp_reason:
        parts.append(cp_reason)

    if parts:
        prefix = "claims pristine=True despite " if report.get("pristine") is True else ""
        findings.append(
            Finding(
                severity=expected_sev,
                source="report.json",
                signal="report_fast_fields",
                detail=prefix + "; ".join(parts),
            )
        )

    wall = report.get("wall_seconds")
    ticks = report.get("game_ticks")
    if (
        isinstance(wall, (int, float))
        and not isinstance(wall, bool)
        and isinstance(ticks, (int, float))
        and not isinstance(ticks, bool)
        and wall >= _MIN_REPORT_WALL_S
        and ticks >= _MIN_REPORT_TICKS
    ):
        eff_ups = ticks / wall
        if eff_ups > _MAX_PRISTINE_UPS:
            findings.append(
                Finding(
                    severity=expected_sev,
                    source="report.json",
                    signal="report_effective_ups",
                    detail=(
                        f"effective UPS {eff_ups:.1f} ({int(ticks)} ticks / {wall:.1f}s) "
                        f"exceeds speed-1 ceiling {_MAX_PRISTINE_UPS:.1f}"
                    ),
                )
            )


def _audit_journal(journal_path: Path, expected_sev: Severity, findings: list[Finding]) -> bool:
    """Audit ``journal.jsonl`` and return True if it records a verified build/craft step."""
    if not journal_path.is_file():
        return False
    entries: list[dict[str, Any]] = []
    try:
        for line in journal_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                entries.append(obj)
    except (OSError, json.JSONDecodeError):
        return False

    has_build_or_craft = any(
        e.get("status") == "verified" and e.get("kind") in ("place", "craft") for e in entries
    )

    ratios: list[float] = []
    for prev, cur in zip(entries, entries[1:], strict=False):
        t0, t1, dur = prev.get("t"), cur.get("t"), cur.get("duration")
        if not (
            isinstance(t0, (int, float))
            and isinstance(t1, (int, float))
            and isinstance(dur, (int, float))
        ):
            continue
        dt = t1 - t0
        if dt > _MIN_JOURNAL_DT_S and dur > _MIN_JOURNAL_DUR_S:
            ratios.append(dur / dt)

    if ratios:
        ratios.sort()
        median = ratios[len(ratios) // 2]
        fast_steps = sum(1 for r in ratios if r > _MAX_PRISTINE_JOURNAL_RATIO)
        if fast_steps >= 3 or (
            fast_steps / len(ratios) >= 0.5 and median > _MAX_PRISTINE_JOURNAL_RATIO
        ):
            findings.append(
                Finding(
                    severity=expected_sev,
                    source="journal.jsonl",
                    signal="journal_speed_ratio",
                    detail=(
                        f"game duration/wall dt median={median:.2f}x "
                        f"({fast_steps}/{len(ratios)} steps > {_MAX_PRISTINE_JOURNAL_RATIO}x)"
                    ),
                )
            )
    return has_build_or_craft


def _audit_run_logs(run_dir: Path, expected_sev: Severity, findings: list[Finding]) -> None:
    for log_path in _iter_run_logs(run_dir):
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        hits: list[tuple[int, str]] = []
        for lineno, line in enumerate(lines, start=1):
            if any(marker in line for marker in RUN_LOG_FAST_MARKERS):
                hits.append((lineno, line.strip()))
        if hits:
            first_no, first_line = hits[0]
            findings.append(
                Finding(
                    severity=expected_sev,
                    source=_rel(log_path, run_dir),
                    signal="run_log_fast_mode",
                    detail=(
                        f"{len(hits)} fast-mode log line(s); "
                        f"first at line {first_no}: {first_line[:160]}"
                    ),
                )
            )


def _audit_player_data(
    game_dir: Path, run_dir: Path, expected_sev: Severity, findings: list[Finding]
) -> None:
    pd_path = game_dir / "player-data.json"
    data = _load_json_dict(pd_path)
    if data is None:
        return
    history = data.get("console-history")
    if isinstance(history, list) and history:
        findings.append(
            Finding(
                severity=expected_sev,
                source=_rel(pd_path, run_dir),
                signal="player_data_console_history",
                detail=f"console-history={history!r}",
            )
        )


def _collect_live_saves(run_dir: Path, game_dir: Path) -> tuple[list[Path], list[Path]]:
    """Return ``(autosaves, all_live_saves)`` excluding oracle subdirectories."""
    autosaves: list[Path] = []
    saves_dir = game_dir / "saves"
    if saves_dir.is_dir():
        autosaves = sorted(p for p in saves_dir.glob("*.zip") if p.is_file())

    seen: set[Path] = set()
    all_saves: list[Path] = []
    for candidate in [*autosaves, run_dir / "resume-start.zip", run_dir / "game-save.zip"]:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        all_saves.append(candidate)
    return autosaves, all_saves


def _audit_saves(
    run_dir: Path,
    game_dir: Path,
    expected_sev: Severity,
    has_gameplay_progress: bool,
    findings: list[Finding],
) -> None:
    autosaves, all_saves = _collect_live_saves(run_dir, game_dir)
    autosave_set = {p.resolve() for p in autosaves}
    autosave_trackers: list[tuple[Path, int | None, int | None]] = []

    for save_path in all_saves:
        ev = inspect_save_zip(save_path)
        if ev is None:
            continue
        rel = _rel(save_path, run_dir)

        if (ev.command_ran is not None and ev.command_ran != 0) or (
            ev.first_command_tick is not None and ev.first_command_tick != _UINT64_MAX
        ):
            findings.append(
                Finding(
                    severity=expected_sev,
                    source=rel,
                    signal="save_command_ran_flag",
                    detail=(
                        f"command_ran={ev.command_ran}, first_command_tick={ev.first_command_tick}"
                    ),
                )
            )

        if ev.command_ran_count or ev.warn_count or ev.tried_count:
            cmd_note = f", sample={list(ev.sample_commands)}" if ev.sample_commands else ""
            findings.append(
                Finding(
                    severity=expected_sev,
                    source=rel,
                    signal="save_console_history",
                    detail=(
                        f"command-ran={ev.command_ran_count}, "
                        f"command-will-disable-achievements={ev.warn_count}, "
                        f"player-tried-using-command={ev.tried_count}{cmd_note}"
                    ),
                )
            )

        if (
            ev.game_speed is not None
            and math.isfinite(ev.game_speed)
            and abs(ev.game_speed - 1.0) > 1e-6
        ):
            findings.append(
                Finding(
                    severity=expected_sev,
                    source=rel,
                    signal="save_game_speed",
                    detail=f"saved game.speed={ev.game_speed:g} (expected 1)",
                )
            )

        if save_path.resolve() in autosave_set:
            autosave_trackers.append((save_path, ev.manual_builds, ev.handcrafted_items))

    # Per-save achievement trackers stay zero in every autosave when achievements
    # were disabled before gameplay progressed.
    if has_gameplay_progress and autosave_trackers:
        known = [t for t in autosave_trackers if t[1] is not None and t[2] is not None]
        if known and all(man == 0 and hc == 0 for _, man, hc in known):
            newest = known[-1][0]
            findings.append(
                Finding(
                    severity=expected_sev,
                    source=_rel(newest, run_dir),
                    signal="save_achievement_trackers_zero",
                    detail=(
                        "you-are-doing-it-right=0 and lazy-bastard=0 across all "
                        f"{len(known)} autosave(s) despite verified gameplay progress"
                    ),
                )
            )


def _audit_achievements_dat(
    game_dir: Path,
    run_dir: Path,
    expected_sev: Severity,
    has_gameplay_progress: bool,
    findings: list[Finding],
) -> None:
    if not has_gameplay_progress:
        return
    ach_path = game_dir / "achievements.dat"
    summary = read_achievements_dat(ach_path)
    if summary is not None and summary.all_known_and_zero():
        findings.append(
            Finding(
                severity=expected_sev,
                source=_rel(ach_path, run_dir),
                signal="achievements_dat_zero",
                detail=(
                    "all tracked achievements (steam-power, automated-construction, "
                    "research-with-automation, mass-production-1, iron-throne-1) "
                    "remain zero despite verified gameplay progress"
                ),
            )
        )


def _audit_game_logs_and_mods(
    game_dir: Path, run_dir: Path, expected_sev: Severity, findings: list[Finding]
) -> None:
    run_logs = {p.resolve() for p in _iter_run_logs(run_dir)}
    for log_path in sorted(game_dir.glob("*.log")):
        if not log_path.is_file() or log_path.resolve() in run_logs:
            continue
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for marker in COMMAND_MARKERS:
                if marker in line:
                    findings.append(
                        Finding(
                            severity=expected_sev,
                            source=_rel(log_path, run_dir),
                            signal="game_log_command_marker",
                            detail=(
                                f"console command marker {marker!r} at line {lineno}: "
                                f"{line.strip()[:160]}"
                            ),
                        )
                    )
                    break

    mod_list = game_dir / "mods" / "mod-list.json"
    data = _load_json_dict(mod_list)
    if data is not None:
        mods = data.get("mods")
        if isinstance(mods, list):
            enabled = {
                str(m["name"])
                for m in mods
                if isinstance(m, dict) and m.get("enabled") and "name" in m
            }
            extra = sorted(enabled - ALLOWED_MODS)
            if extra:
                findings.append(
                    Finding(
                        severity=FAIL,
                        source=_rel(mod_list, run_dir),
                        signal="unexpected_mods",
                        detail=f"unexpected mods enabled: {extra}",
                    )
                )


def audit_run_dir(run_dir: Path | str) -> list[Finding]:
    """Audit a Factorio run directory (or bare game write-dir) for console taint.

    Returns a list of :class:`Finding` objects:

    - Clean pristine runs return ``[]``.
    - Declared fast runs return an informational ``fast_mode_expected`` finding
      (``"fast, commands expected ..."``) plus informational findings for every
      detected command/speed/achievement signal; unexpected mods still fail.
    - Runs claiming pristine return ``severity="fail"`` findings for every
      detected command, speed, fast-mode, disabled-achievement, or mod signal.
    """
    root = Path(run_dir).resolve()
    game_dir = root / "game" if (root / "game").is_dir() else root
    report = _load_json_dict(root / "report.json")

    declared_fast, decl_source, decl_reason = _detect_fast_declaration(root, report)
    expected_sev: Severity = INFO if declared_fast else FAIL

    findings: list[Finding] = []
    if declared_fast:
        findings.append(
            Finding(
                severity=INFO,
                source=decl_source,
                signal="fast_mode_expected",
                detail=f"fast, commands expected ({decl_reason})",
            )
        )

    if report is not None:
        _audit_report(report, expected_sev, findings)

    journal_has_build = _audit_journal(root / "journal.jsonl", expected_sev, findings)

    verified_steps = report.get("verified_steps", 0) if report is not None else 0
    milestones = report.get("milestones_reached", []) if report is not None else []
    has_gameplay_progress = (
        (isinstance(verified_steps, int) and verified_steps >= _MIN_STEPS_FOR_ACHIEVEMENT_CHECK)
        or (isinstance(milestones, list) and len(milestones) > 0)
        or journal_has_build
    )

    _audit_run_logs(root, expected_sev, findings)
    _audit_player_data(game_dir, root, expected_sev, findings)
    _audit_saves(root, game_dir, expected_sev, has_gameplay_progress, findings)
    _audit_achievements_dat(game_dir, root, expected_sev, has_gameplay_progress, findings)
    _audit_game_logs_and_mods(game_dir, root, expected_sev, findings)
    return findings
