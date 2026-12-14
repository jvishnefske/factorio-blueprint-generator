# Pristine Audit: Forensic Evidence of Console Use in Factorio 2.0.77 Run Directories

## Why `assert_pristine` Missed `--fast 10`

`assert_pristine(workdir)` in `live/oracle.py` scans top-level `*.log` files in the game's
write-dir (`game/factorio-current.log`, `game/game.log`, etc.) for `COMMAND_MARKERS`
(`[COMMAND]`, `tried using the command`, `Using Lua console commands will disable achievements`)
and verifies `mods/mod-list.json` against `ALLOWED_MODS`.

Factorio 2.0.77's **headless server** (`--start-server`) writes `[COMMAND]` and `[WARNING]` lines
to stdout, which is why `oracle/server-stdout.log` trips `assert_pristine`. Factorio's **GUI
client** does **not** log `/c` commands, achievement warnings, or `game.speed` changes to
`factorio-current.log` or stdout (`game.log`). Comparing `run-20261212-202530` (`--fast 10`,
80 console commands typed into the GUI window) against `run-20261212-204425` (speed 1,
`pristine: true`) shows their `game/factorio-current.log` and `game/game.log` files are
line-for-line identical after normalizing timestamps, run paths, free disk space, and `DISPLAY`.

## Corpus Inspected

All findings below come exclusively from the 27 existing run directories under
`~/.hermes/cache/scratch/fbot/runs/` (105 live save `.zip` archives plus headless oracle copies;
the game was never started):

- **Pristine speed-1 runs (16 dirs):** 2 with `"pristine": true` (`run-20261212-204425`,
  `run-20261213-185048`), 12 pre-fast-mode speed-1 runs (`run-20261211-143212` through
  `run-20261212-165128`), and 2 early-abort runs (`run-20261211-142736`, `run-20261211-144236`).
- **Fast runs with GUI console commands (10 dirs):** `run-20261212-193756` (2 commands),
  `run-20261212-200208` (6), `run-20261212-201444` (34), `run-20261212-202530` (80),
  `run-20261212-204422` (18), `run-20261212-205503` (76), `run-20261213-213438` (22), and
  resumed fast runs `run-20261213-214031` (70), `run-20261213-215547` (48),
  `run-20261213-223312` (118).
- **Aborted fast run before boot completed (1 dir):** `run-20261212-193710` (no `report.json`,
  `run.log` contains `[speedrun] FAST MODE: game.speed=10 ...`).
- **Headless `/c` saves for cross-check:** `oracle/saves/oracle-copy.zip` (0 connected players,
  `game.speed == 1.0`, one `/c` dump) and `game/oracle-progress/saves/oracle-copy.zip` (1 player,
  `game.speed == 1.0`, one `/c` progress dump).

## Evidence Sources Table

| Source (path in run dir) | Distinguishes fast / commands from pristine? | Exact strings, fields, or binary markers (fast vs pristine) | Notes / caveats |
|---|---|---|---|
| `game/player-data.json` | **Yes** | Fast (10/10): top-level `"console-history"` list present and non-empty, e.g. `["/c game.speed=10"]` (`193756`) or `["/c game.speed=1", "/c game.speed=10"]` (`202530`). Pristine (15/15): `"console-history"` key absent. | Written directly by Factorio GUI on clean shutdown (`rig.close()`). Absent if game crashed before exit (`193710`, `142736`). |
| Saves (`game/saves/*.zip`, `resume-start.zip`, `game-save.zip`) — `level.dat*` command-ran flag & first-command tick | **Yes** | Immediately before the 24-byte anchor `\xff*16 + b"PF\x00\x00\x00\x00\x00\x00"` (the uint64 `18000` preceding `\x04base\x092.0.0.lua\x00`): byte `-11` is `0x01` in 100% of fast & oracle-tainted saves vs `0x00` in 100% of pristine saves; bytes `-10..-9` are `0x00 0x01`; bytes `-8..0` (`<Q`) are the exact `first_command_tick` (e.g. `2393` in `202530`, `2332` in `193756`, `14` in `oracle-copy.zip`) vs `0xFFFFFFFFFFFFFFFF` in 100% of pristine saves. | **Strongest game-generated signal.** Verified on 105/105 live saves (`bad_anchors=0`). Permanent: survives 50+ console messages, resetting `game.speed=1`, checkpoint resume (`214031`–`223312` inherit tick `2351`), and headless `/c` with 0 players. |
| Saves — `level.dat*` player console history (`LocalisedString`) | **Yes** | Serialized in the player's 50-entry ring buffer between `PF\x00...` and `\x03top\x00\x00\x00\x00`: `b"\x01\x0bcommand-ran"` followed by `\x02\x02<len><player>\x00\x02<len><lua_cmd>\x00` (e.g. `player`, `game.speed=10`, `game.speed=1`; 1–49 hits in every fast autosave, 0 in pristine); plus `b"\x01!command-will-disable-achievements"` and `b"\x01\x1aplayer-tried-using-command"` when <50 messages have scrolled (1 each in `193756`, `200208`, `201444`, `204422`, `213438`, `oracle-progress`; 0 in pristine). | Ring buffer holds at most 50 entries (`0x32 0x00`), so early warning entries scroll off after ~50 commands/researches, while `command-ran` entries remain for recent commands. |
| Saves — `level.dat*` saved `game.speed` | **Yes** | 8-byte IEEE-754 `<d` immediately between `b"\x04base\x092.0.0.lua\x00"` and `b"\x07\x00\x00\x00!construct-with-robots-achievement"`: `10.0` (`0000000000002440`) in 100% of fast saves vs `1.0` (`000000000000f03f`) in 100% of pristine saves. | Verified on 105/105 live saves. `game.speed != 1.0` cannot happen without a console command or mod. Would read `1.0` for non-speed `/c` commands (`oracle-copy.zip`) or if speed were reset to `1.0` before saving. |
| Saves — `level.dat*` per-save achievement trackers | **Yes (corroborating)** | Immediately after `game.speed`: `\x16you-are-doing-it-right` followed by `<II` (`manual_count` at offset +27..+31) and `\x0clazy-bastard` followed by `<I` (`handcraft_count` at offset +13..+17). Pristine runs with `verified_steps >= 5`: `manual >= 1`, `handcraft >= 1` (`17`, `112` at M3). Fast runs (10/10, 18–332 steps): both remain `0`. | Only meaningful once the run has placed/crafted items (`verified_steps >= 5` or verified `place`/`craft` steps); a 0-step pristine save also has `0, 0`. |
| `game/achievements.dat` | **Yes (corroborating)** | Binary achievement store (6,754 bytes). Progress section (`rfind`): `use-entity-in-energy-production-achievement\x0bsteam-power` (`u8`), `construct-with-robots-achievement\x16automated-construction` (`<II` robot/manual), `research-with-science-pack-achievement\x18research-with-automation` (`u8`), `produce-achievement\x11mass-production-1` (`<d`), `produce-per-hour-achievement\x0diron-throne-1` (`<d`). Pristine runs with `verified_steps >= 5` (11/11): non-zero (`automated-construction` manual `1..34`; M3 runs unlock `steam-power=1`, `research-with-automation=1`, `mass-production-1 >= 10.0`, `iron-throne-1 >= 405.0`). Fast runs (10/10, even 332 steps / M3): all `0` (byte-identical to a 0-step run). | Written by Factorio on clean exit. Only flags when the run actually progressed (`verified_steps >= 5`, non-empty `milestones_reached`, or a verified `place` step in `journal.jsonl`) so 0-step pristine runs never false-positive. |
| `report.json` (metadata fields) | **Yes** | Fast runs (10/10): `"fast": 10` (`> 1`), `"pristine": false`, `"fast_mode": {"command": "/c game.speed=10", "commands_sent": 80, ...}`, `"--fast"` in `"argv"`, `"clock": {"speed": 10.0, ...}`, and on resumed fast runs `"from_checkpoint": {"fast": 10, "pristine": false, ...}`. Pristine runs: `"fast": null` (or absent), `"pristine": true` (or absent on older runs), no `"fast_mode"`, no `"--fast"` in `"argv"`, `"clock.speed": 1.0` (or absent). | Self-reported by `live/speedrun.py`; also defines whether a run declares itself fast vs claims pristine. |
| `report.json` (derived effective UPS: `game_ticks / wall_seconds`) | **Yes** | Fast runs (10/10): `365.2`–`583.2` UPS (`game_ticks / wall_seconds`). Pristine runs (12/12 with `wall_seconds > 0`): `58.1`–`59.9` UPS (Factorio caps speed-1 simulation at 60 UPS). | Catches a fast run even if `fast`/`pristine`/`fast_mode` fields were stripped or falsified. Threshold `> 65.0` UPS (with `wall_seconds >= 5.0` and `game_ticks >= 300`). |
| `journal.jsonl` (game-clock `duration` vs wall-clock `t`) | **Yes** | Each JSONL step has wall Unix timestamp `"t"` and game-clock `"duration"` (seconds at 60 ticks/s). For consecutive steps with `dt = t[i] - t[i-1] > 0.2` and `duration > 0.5`: pristine runs (12/12) have median `duration / dt` in `0.69`–`1.00`, max `1.03`, **0 steps** `> 1.5`; fast runs (10/10) have median `7.96`–`9.91` and nearly 100% of steps `> 1.5` (e.g. 188/188 in `202530`). | Independent of `report.json` flags; immune to resume wall-clock gaps (which only enlarge `dt` on the single boundary step). |
| `run.log` (and top-level `run*.log`, `*.stdout`) | **Yes** | Bot progress log. Fast runs (11/11 including aborted `193710`): `[speedrun] FAST MODE: game.speed=10 through the console; ...`, `[fast] sent '/c game.speed=10' ...`, `[fast] '/c game.speed=10' ...`, `[fast] the game already runs at ... UPS (speed 10); no command sent`, and (post-`4897c47`) `[speedrun] fast mode: not pristine - ... console commands typed ...`. Pristine runs (16/16): none of these lines appear. | `assert_pristine` only scanned `game/*.log`, never the top-level `run.log`. Sibling `*.stdout` (e.g. `run-20261212-165128.stdout`) mirrors `run.log`. |
| `game/factorio-current.log` & `game/factorio-previous.log` | **No** (GUI `/c` blind spot) | Identical between `202530` (80 GUI commands) and `204425` (0 commands) after normalizing timestamps, paths, disk MB, and `DISPLAY`. Zero `COMMAND_MARKERS` in all 27 runs. | Still scanned by `live/pristine_audit.py` for `COMMAND_MARKERS` to preserve parity with headless-server checks. |
| `game/game.log` (GUI stdout/stderr) | **No** (GUI `/c` blind spot) | Identical between `202530` (80 GUI commands) and `204425` (0 commands) after normalizing timestamps, paths, disk MB, and `DISPLAY`. Zero `COMMAND_MARKERS` in all 27 runs. | Still scanned for `COMMAND_MARKERS` (catches headless `--start-server` stdout if run in a bare workdir). |
| `game/tips-and-tricks.log` | **No** | Only records tip unlock/skip ticks (e.g. `69510 - 00:19:18 - Clear cursor - completed (skipped)`). No console or achievement-disabled lines. | Higher ticks in fast runs are a side effect of frame-paced actions, not a direct command marker. |
| `game/config.ini` | **No** | Byte-for-byte identical across all 27 runs except `write-data=<run_dir>/game`. | No fast/command setting is written here. |
| `game/mods/mod-list.json` | **No** (mods only) | Identical across all 27 runs (`base`, `elevated-rails`, `quality`, `space-age` enabled). | Still checked against `ALLOWED_MODS` because extra mods taint a run even in fast mode. |
| Save zip `level.datmetadata` | **No** | 8-byte `<Q` equal to the total uncompressed byte size of `level.dat0..N` (e.g. `6792307` in `202530`). | Pure byte-length metadata; no command or achievement flag. |
| Save zip `script.dat` | **No** | Identical 1,222 bytes across played fast and pristine saves (1,211 bytes on fresh `--create` save). | Only holds freeplay scenario Lua `storage` (`created_items`, etc.). |
| Save zip `level-init.dat` | **No** | Identical 1,031,500 bytes across all runs on the same seed. | Snapshot of initial map creation state before any ticks or commands. |
| Save zip `info.json`, `description.json`, `control.lua` | **No** | Always `null\n`, `{"order": "a", "multiplayer-compatible": true, "is-main-game": true}`, and `require('__base__/script/freeplay/control.lua')`. | Static scenario metadata. |
| Save zip `level.dat0` header byte `0x27` | **No** (GUI vs GUI) | `0x01` in both GUI fast and GUI pristine saves; `0x03` only in headless `--start-server` saves (`oracle-copy.zip`). | Reflects server/multiplayer save mode, not GUI console use. |
| `oracle/*` & `game/oracle-progress/*` | **Excluded (oracle copies)** | Always contain `[COMMAND]` / `tried using the command` / `Using Lua console commands will disable achievements` in `server-stdout.log`, and `command_ran=1` in `saves/oracle-copy.zip`, on **both** pristine and fast runs. | Expected taint on isolated save copies (`live/oracle.py`). Audits must never treat these subdirectories as taint of the live run. |
| `map-gen-settings.json`, `state-offsets.json`, `walkmem-offsets.json` | **No** | Byte-for-byte identical between `202530` and `204425`. | Static run inputs / memory-offset caches. |

## Binary Layouts Verified in Factorio 2.0.77

All offsets below were verified with zero failures across all 105 live saves (`game/saves/*.zip`,
`game-save.zip`, `resume-start.zip`) and the headless oracle copies.

### 1. `level.dat*` Tail (within the last 30 KB of the decompressed stream)

Factorio splits `level.dat` into zlib-compressed 1 MiB chunks (`level.dat0`, `level.dat1`, ...).
Decompressing the last two chunks (`dats[-2:]`, at most 2 MiB) always contains all four save-level
signals (maximum observed distance from end of stream: 29,461 bytes):

1. **Map command-ran flag and first-command tick** (immediately before
   `b"\xff" * 16 + b"PF\x00\x00\x00\x00\x00\x00"`):
   - Offset `-11` (1 byte): `command_ran` (`0x00` pristine, `0x01` any `/c` command ever executed,
     including headless `/c` with 0 players).
   - Offset `-10..-9` (2 bytes): `0x00 0x01`.
   - Offset `-8..0` (`<Q`): `first_command_tick` (`0xFFFFFFFFFFFFFFFF` when pristine; exact game
     tick of the first `/c` attempt when tainted).
2. **Player console history** (between `PF\x00...` and `\x03top\x00\x00\x00\x00`):
   - Up to 50 serialized `LocalisedString` entries prefixed by an 8-byte `<Q` tick and `0x01` +
     length-prefixed key:
     - `\x01\x0bcommand-ran\x02\x02<len><player>\x00\x02<len><lua_command>\x00`
     - `\x01!command-will-disable-achievements\x00`
     - `\x01\x1aplayer-tried-using-command\x02\x02<len><player>\x00\x02<len><lua_command>\x00`
3. **Saved `game.speed`**:
   - Exact 8 bytes (`<d`) between `b"\x04base\x092.0.0.lua\x00"` and
     `b"\x07\x00\x00\x00!construct-with-robots-achievement"`.
4. **Per-save achievement trackers**:
   - `\x16you-are-doing-it-right` followed by `<II` (`(robot_builds, manual_builds)`).
   - `\x0clazy-bastard` followed by `<I` (`handcrafted_items`).

### 2. `game/achievements.dat`

6,754-byte binary file. The first section maps prototype names to uint16 IDs; the second section
(located via `rfind`) stores per-achievement progress immediately after `<type><len><name>`:

- `use-entity-in-energy-production-achievement\x0bsteam-power` -> `u8` unlocked (`0` or `1`)
- `construct-with-robots-achievement\x16automated-construction` -> `<II` `(robot_count, manual_count)`
- `research-with-science-pack-achievement\x18research-with-automation` -> `u8` unlocked (`0` or `1`)
- `produce-achievement\x11mass-production-1` -> `<d` total count
- `produce-per-hour-achievement\x0diron-throne-1` -> `<d` peak per-hour rate

## Classification Policy in `live/pristine_audit.py`

`audit_run_dir(run_dir) -> list[Finding]` inspects all distinguishing signals above (plus the
existing `game/*.log` `COMMAND_MARKERS` and `mods/mod-list.json` `ALLOWED_MODS` checks) and
excludes `oracle/` and `game/oracle-progress/`.

- **Declared fast runs** (`report.json` has `pristine is not True` and `fast > 1` or `fast_mode` /
  `--fast` / fast checkpoint; or `report.json` is absent and `run.log` has `[speedrun] FAST MODE:`):
  - Emits an informational finding (`severity="info"`, `signal="fast_mode_expected"`) whose detail
    begins with `"fast, commands expected"`.
  - All command, speed, and disabled-achievement signals are still collected and returned with
    `severity="info"` so callers can inspect the full evidence without failing the audit.
  - Unexpected mods in `mods/mod-list.json` are still `severity="fail"` (mods are never expected).
- **Runs claiming pristine** (`report.json` has `pristine is True`, or no fast-mode declaration):
  - Clean runs return `[]`.
  - Any command, speed, fast-mode, disabled-achievement, or mod signal is returned with
    `severity="fail"`. A contradictory report that sets both `pristine: true` and `fast: 10` (or
    any other fast/command evidence) produces `severity="fail"` findings.

## Wiring Into `live/oracle.py` (Without Editing `live/oracle.py` Yet)

`live/oracle.py` currently defines `assert_pristine(workdir: Path) -> None` and is called in two
layouts:

1. **Speedrun run directory (`live/speedrun.py`):** currently passes `workdir / "game"` at line 612
   *after* `rig.close()` (line 609). Passing the run directory `workdir` instead of
   `workdir / "game"` lets `audit_run_dir` inspect `report.json`, `journal.jsonl`, `run.log`,
   `game-save.zip`, `resume-start.zip`, **and** everything under `game/` (`player-data.json`,
   `saves/*.zip`, `achievements.dat`, `mods/mod-list.json`, `*.log`). Keeping `rig.close()`
   before the audit is essential because Factorio flushes `game/player-data.json` and
   `game/achievements.dat` on clean exit.
2. **Bare Factorio write-dir (`tests/test_oracle.py`, `live/mission_first_plates.py`,
   `tests/test_state_game.py`):** passes a write-dir with no `game/` subdirectory.
   `audit_run_dir` automatically detects whether `(path / "game").is_dir()` exists and falls back
   to treating `path` itself as `game_dir`, so existing callers work unchanged.

Minimal wiring change in `live/oracle.py`:

```python
from live.pristine_audit import FAIL, audit_run_dir


def assert_pristine(workdir: Path) -> None:
    """Raise if ``workdir`` (a run dir or bare Factorio write-dir) has any
    pristine-audit failures."""
    findings = audit_run_dir(workdir)
    failures = [f for f in findings if f.severity == FAIL]
    if failures:
        summary = "; ".join(f"{f.source} [{f.signal}]: {f.detail}" for f in failures)
        raise RuntimeError(f"pristine audit failed ({len(failures)} findings): {summary}")
```

And in `live/speedrun.py` (when ready to wire in):
- Call `assert_pristine(workdir)` (passing the run root rather than `workdir / "game"`), **after**
  `rig.close()` and **before** `stamp_report` (or pass `fast` context so `audit_verdict` handles
  informational fast-run findings vs failures on runs claiming pristine).
- Note that in `tests/test_oracle.py`, `test_assert_pristine_fails_on_oracle_run` asserts
  `pytest.raises(RuntimeError, match="console command")` and
  `test_assert_pristine_rejects_extra_mods` asserts `match="cheaty-mod"`. Because
  `live/pristine_audit.py` includes `"console command"` in `game_log_command_marker` details and
  lists the unexpected mod names in `unexpected_mods` details, both existing tests continue to
  match without modification.
