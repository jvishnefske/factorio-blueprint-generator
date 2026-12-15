"""Milestone checkpoints: save a live run at a milestone, start a run there.

A long run spends most of its wall time replaying milestones that already
work. A checkpoint is what a later run needs to start at a milestone instead:

    <root>/<milestone>-<run-id>/
        save.zip         the first autosave written after the milestone was reached
        mission.json     the mission the run was playing
        map.json         the oracle's map (the compiler's terrain)
        journal.jsonl    the run's journal, rolled back to the save
        checkpoint.json  what this is: milestone, run, tick, fast/pristine, compile config

Capture (`Checkpointer`): the supervisor tells it when a milestone is reached;
the game autosaves every two game minutes, and the first autosave whose mtime is
after that moment holds every step of the milestone, so that file is copied.
Nothing is typed into the game for it.

Resume (`prepare_resume` + `seed_workdir`): the run recompiles the mission with
*today's* compiler (the reason to resume is usually a compiler fix after the
milestone), then checks that every step of every milestone the checkpoint
reached is still compiled exactly the same way - same id, kind, parameters. If
one differs, the game in the save was not built by the plan we are about to
continue, and resuming is refused with the first difference. Steps the journal
verified are skipped only where the new mission has them unchanged.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from live.engine import VERIFIED, verified_steps
from live.mission import Mission, Step

#: The files a checkpoint directory holds.
SAVE, MISSION, MAP, JOURNAL, META = (
    "save.zip",
    "mission.json",
    "map.json",
    "journal.jsonl",
    "checkpoint.json",
)
#: The name the save gets in a seeded run's game/saves: an autosave name, so the
#: run's own restart logic ("boot the newest autosave") finds it until the game
#: writes a newer one.
SEEDED_SAVE = "_autosave-checkpoint.zip"
#: An autosave younger than this may still be being written.
SAVE_SETTLE_S = 2.0
#: Checkpoints share a disk budget; the newest of each milestone is never pruned.
CHECKPOINT_CAP_BYTES = 4 * 1024**3


class CheckpointError(RuntimeError):
    """A checkpoint cannot be written or resumed from."""


def checkpoint_root() -> Path:
    """``$FBOT_CHECKPOINTS``, else beside the default run directories."""
    env = os.environ.get("FBOT_CHECKPOINTS")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "factorio-bot" / "checkpoints"


def newest_autosave(game_dir: Path) -> Path | None:
    saves = sorted(
        (Path(game_dir) / "saves").glob("_autosave*.zip"), key=lambda p: p.stat().st_mtime
    )
    return saves[-1] if saves else None


def step_fingerprint(step: Step) -> str:
    """What makes two compiled steps "the same action": kind, params, milestone."""
    return json.dumps(
        {"kind": step.kind, "params": step.params, "milestone": step.milestone}, sort_keys=True
    )


def milestones_done(mission: Mission, verified: set[str]) -> list[str]:
    """Milestones (in mission order) all of whose steps are verified."""
    done = []
    for ms in mission.milestones():
        steps = [s for s in mission.steps if s.milestone == ms]
        if steps and all(s.id in verified for s in steps):
            done.append(ms)
    return done


def _rollback(lines: list[str], cutoff: float) -> list[str]:
    """Journal lines with every verified entry newer than `cutoff` dropped."""
    out = []
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("status") == VERIFIED and float(entry.get("t", 0.0)) > cutoff:
            continue
        out.append(json.dumps(entry))
    return out


def write_checkpoint(
    workdir: Path,
    milestone: str,
    save: Path,
    root: Path,
    info: dict | None = None,
) -> Path:
    """Copy the run's state at `save` into ``root/<milestone>-<run-id>/``.

    The journal is cut at the save's mtime (what happened after it is not in the
    save), and the milestone must still be complete in the cut journal -
    otherwise the save is older than the milestone and is no checkpoint of it.
    Written to a temporary directory and renamed, so a half-written checkpoint
    is never found.
    """
    workdir, save, root = Path(workdir), Path(save), Path(root)
    mission_path = workdir / MISSION
    if not mission_path.exists():
        raise CheckpointError(f"no {MISSION} in {workdir}")
    mission = Mission.load(mission_path)
    cutoff = save.stat().st_mtime
    journal = workdir / JOURNAL
    lines = journal.read_text().splitlines() if journal.exists() else []
    kept = _rollback(lines, cutoff)
    verified = {
        json.loads(x)["step"]
        for x in kept
        if json.loads(x).get("status") == VERIFIED and json.loads(x).get("step")
    }
    reached = milestones_done(mission, verified)
    if milestone not in reached:
        raise CheckpointError(
            f"{save.name} (mtime {cutoff:.0f}) predates {milestone}: not all its steps "
            "are verified before it"
        )
    try:
        with zipfile.ZipFile(save) as zf:
            bad = zf.testzip()
    except zipfile.BadZipFile as exc:
        raise CheckpointError(f"{save} is not a complete zip: {exc}") from exc
    if bad is not None:
        raise CheckpointError(f"{save} has a corrupt member {bad}")

    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{milestone}-{workdir.name}"
    tmp = root / f".{dest.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    shutil.copy2(save, tmp / SAVE)
    shutil.copyfile(mission_path, tmp / MISSION)
    if (workdir / MAP).exists():
        shutil.copyfile(workdir / MAP, tmp / MAP)
    (tmp / JOURNAL).write_text("".join(x + "\n" for x in kept))
    meta = {
        "milestone": milestone,
        "run_id": workdir.name,
        "source_workdir": str(workdir),
        "source_save": save.name,
        "save_mtime": cutoff,
        "milestones_reached": reached,
        "verified_steps": len(verified),
        "config": mission.meta.get("config"),
        "created": time.time(),
        **(info or {}),
    }
    (tmp / META).write_text(json.dumps(meta, indent=1))
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    return dest


def load_checkpoint(path: Path) -> dict:
    """checkpoint.json of a checkpoint directory, after checking it is complete."""
    path = Path(path)
    missing = [n for n in (SAVE, MISSION, MAP, JOURNAL, META) if not (path / n).exists()]
    if missing:
        raise CheckpointError(f"{path} is not a checkpoint: missing {', '.join(missing)}")
    meta = json.loads((path / META).read_text())
    meta["dir"] = str(path)
    return meta


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def prune(root: Path, cap: int | None = None, log=print) -> list[Path]:
    """Delete the oldest checkpoints until the total fits `cap`.

    The newest checkpoint of each milestone is never deleted: it is the one a
    run would start from.
    """
    cap = CHECKPOINT_CAP_BYTES if cap is None else cap
    root = Path(root)
    if not root.exists():
        return []
    dirs = [d for d in root.iterdir() if d.is_dir() and (d / META).exists()]
    sizes = {d: _size(d) for d in dirs}
    total = sum(sizes.values())
    newest: dict[str, Path] = {}
    for d in sorted(dirs, key=lambda d: d.stat().st_mtime):
        newest[d.name.split("-", 1)[0]] = d
    gone = []
    for d in sorted(dirs, key=lambda d: d.stat().st_mtime):
        if total <= cap:
            break
        if d in newest.values():
            continue
        try:
            shutil.rmtree(d)
        except OSError as exc:
            log(f"[checkpoint] could not delete {d}: {exc}")
            continue
        total -= sizes[d]
        gone.append(d)
    return gone


@dataclass
class Checkpointer:
    """Watches a live run and writes a checkpoint after each milestone.

    `observe` is a supervisor observer; on a "milestone" event it remembers the
    moment, and on every event it looks for an autosave written after it.
    """

    workdir: Path
    root: Path
    info: dict = field(default_factory=dict)
    log: object = print
    clock: object = time.time
    pending: list[tuple[str, float]] = field(default_factory=list)
    written: dict[str, Path] = field(default_factory=dict)
    #: False until this process plays a step. A resumed run announces the
    #: milestones it adopts from the journal before that; those were reached
    #: (and checkpointed) by an earlier process.
    playing: bool = False

    def observe(self, event: str, step, result=None) -> None:
        if event == "step":
            self.playing = True
        if event == "milestone" and self.playing and step.milestone not in self.written:
            self.pending.append((step.milestone, self.clock()))
        self.poll()

    def poll(self) -> None:
        if not self.pending:
            return
        save = newest_autosave(Path(self.workdir) / "game")
        if save is None:
            return
        mtime = save.stat().st_mtime
        if self.clock() - mtime < SAVE_SETTLE_S:
            return  # may still be being written; the next event looks again
        still = []
        for milestone, reached_at in self.pending:
            if mtime <= reached_at:
                still.append((milestone, reached_at))
                continue
            try:
                dest = write_checkpoint(self.workdir, milestone, save, self.root, self.info)
            except (CheckpointError, OSError) as exc:
                self.log(f"[checkpoint] {milestone}: not written: {exc}")
                continue
            self.written[milestone] = dest
            self.log(f"[checkpoint] {milestone} saved to {dest} (from {save.name})")
            prune(self.root, log=self.log)
        self.pending = still

    def flush(self, timeout: float, sleep, step: float = 2.0) -> None:
        """Wait (game time, through `sleep`) for the autosave a pending milestone needs.

        The run stops right after its last milestone, before the game's next
        autosave; the game keeps running while this waits for it.
        """
        waited = 0.0
        self.poll()
        while self.pending and waited < timeout:
            sleep(step)
            waited += step
            self.poll()
        for milestone, _ in self.pending:
            self.log(f"[checkpoint] {milestone}: no autosave after it within {timeout:.0f} s")


@dataclass
class ResumePlan:
    mission: Mission
    keep: set[str]
    reached: list[str]
    dropped: list[str]


def prepare_resume(checkpoint: Path, new_mission: Mission) -> ResumePlan:
    """Which steps of `new_mission` a run from `checkpoint` skips.

    Every step of the checkpoint's reached milestones must be in the new
    mission unchanged, and the new mission must not add steps to them;
    otherwise `CheckpointError`. Verified steps past those milestones are kept
    when unchanged and listed in `dropped` when not (their effects are in the
    save but the new plan does not vouch for them).
    """
    checkpoint = Path(checkpoint)
    old = Mission.load(checkpoint / MISSION)
    verified = verified_steps(checkpoint / JOURNAL)
    reached = milestones_done(old, verified)
    old_fp = {s.id: step_fingerprint(s) for s in old.steps}
    new_fp = {s.id: step_fingerprint(s) for s in new_mission.steps}
    for ms in reached:
        old_ids = [s.id for s in old.steps if s.milestone == ms]
        new_ids = [s.id for s in new_mission.steps if s.milestone == ms]
        for sid in old_ids:
            if sid not in new_fp:
                raise CheckpointError(f"{ms}: step {sid} is no longer compiled")
            if new_fp[sid] != old_fp[sid]:
                raise CheckpointError(
                    f"{ms}: step {sid} is compiled differently now:\n  was {old_fp[sid]}\n"
                    f"  now {new_fp[sid]}"
                )
        extra = [sid for sid in new_ids if sid not in old_fp]
        if extra:
            raise CheckpointError(f"{ms}: the compiler now adds steps {extra[:5]}")
    keep = {sid for sid in verified if sid in new_fp and new_fp[sid] == old_fp.get(sid)}
    dropped = sorted(verified - keep)
    return ResumePlan(mission=new_mission, keep=keep, reached=reached, dropped=dropped)


def seed_workdir(checkpoint: Path, workdir: Path, plan: ResumePlan) -> Path:
    """Lay out a fresh run directory that resumes at the checkpoint.

    Writes the new mission, the map, a journal holding only the kept verified
    entries, and the save both as ``game-save.zip`` and as an autosave in
    ``game/saves`` (mtime preserved, so the journal cut stays consistent).
    Returns the save the run should boot.
    """
    checkpoint, workdir = Path(checkpoint), Path(workdir)
    if (workdir / MISSION).exists() or (workdir / JOURNAL).exists():
        raise CheckpointError(f"{workdir} already holds a run; use a new --workdir")
    workdir.mkdir(parents=True, exist_ok=True)
    plan.mission.save(workdir / MISSION)
    shutil.copyfile(checkpoint / MAP, workdir / MAP)
    kept = []
    for line in (checkpoint / JOURNAL).read_text().splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("status") == VERIFIED and entry.get("step") in plan.keep:
            entry["detail"] = f"from checkpoint {checkpoint.name}: {entry.get('detail', '')}"
            kept.append(json.dumps(entry))
    (workdir / JOURNAL).write_text("".join(x + "\n" for x in kept))
    saves = workdir / "game" / "saves"
    saves.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint / SAVE, saves / SEEDED_SAVE)
    shutil.copy2(checkpoint / SAVE, workdir / "game-save.zip")
    return workdir / "game-save.zip"
