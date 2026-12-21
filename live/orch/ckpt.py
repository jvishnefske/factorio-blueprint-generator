"""Headless checkpoints: what a job needs to continue in a fresh game server.

One directory per checkpoint, written to a temporary name and renamed into
place, so a directory with a ``manifest.json`` is always complete::

    <job_dir>/checkpoints/<tick:010d>-<reason>-r<run>/
        save.zip        the game, saved at an exact tick boundary (the server is
                        paused between console commands; ``game.server_save``)
        journal.jsonl   the Engine journal up to this boundary (steps verified so far)
        mission.json    the mission being played (hash in the manifest)
        backend.json    backend state that is not in the save: the clock origin
                        (start tick), approach walks, trace position, rollout state
        manifest.json   format, job/run, tick, reason, milestone, verified step ids,
                        mission sha256, compile settings, provenance, and the
                        sha256 of every other file

Relation to live/checkpoint.py (the GUI runs' C1 milestone checkpoints): the
same idea - a save plus the journal rolled back to it plus the mission - and the
same file names for those three, but the source is different. A GUI checkpoint
copies the game's own autosave after the fact and must cut the journal at the
save's mtime; a headless one is taken *at* a step boundary with the game paused,
so the journal needs no cut and the tick is exact. The GUI's recompile-and-compare
resume (``prepare_resume``) is not used: a headless resume plays the stored
mission, verified by hash.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

FORMAT = "fbot-orch-checkpoint/1"
SAVE, JOURNAL, MISSION, BACKEND, MANIFEST = (
    "save.zip",
    "journal.jsonl",
    "mission.json",
    "backend.json",
    "manifest.json",
)
#: Reasons a checkpoint is written.
REASONS = ("preempt", "periodic", "milestone", "final", "manual")


class CheckpointError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_zip(path: Path) -> None:
    """CheckpointError unless `path` is a readable zip whose members all pass CRC."""
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
            if not zf.namelist():
                raise CheckpointError(f"{path}: empty zip")
    except zipfile.BadZipFile as exc:
        raise CheckpointError(f"{path}: not a zip ({exc})") from exc
    if bad is not None:
        raise CheckpointError(f"{path}: member {bad} fails its CRC")


def checkpoint_name(tick: int, reason: str, run_id: int | None) -> str:
    return f"{int(tick):010d}-{reason}-r{run_id or 0}"


def write(
    dest_root: Path,
    *,
    tick: int,
    reason: str,
    save: Path,
    journal: Path | None,
    mission: Path | None,
    backend: dict,
    meta: dict,
    run_id: int | None = None,
) -> tuple[Path, str]:
    """Assemble a checkpoint under `dest_root`; returns (dir, manifest sha256).

    `save` is verified as a zip before anything is written. `meta` lands in the
    manifest (job id, kind, milestone, verified step ids, compile settings, ...).
    """
    if reason not in REASONS:
        raise CheckpointError(f"unknown checkpoint reason {reason!r}")
    verify_zip(save)
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    final = dest_root / checkpoint_name(tick, reason, run_id)
    n = 1
    while final.exists():  # two milestones can end on one tick (a wait that already holds)
        n += 1
        final = dest_root / f"{checkpoint_name(tick, reason, run_id)}-{n}"
    tmp = dest_root / f".tmp-{final.name}-{time.time_ns()}"
    tmp.mkdir()
    try:
        shutil.copyfile(save, tmp / SAVE)
        if journal is not None and Path(journal).exists():
            shutil.copyfile(journal, tmp / JOURNAL)
        else:
            (tmp / JOURNAL).write_text("")
        if mission is not None:
            shutil.copyfile(mission, tmp / MISSION)
        (tmp / BACKEND).write_text(json.dumps(backend, indent=1, sort_keys=True))
        files = {p.name: sha256_file(p) for p in sorted(tmp.iterdir()) if p.is_file()}
        manifest = {
            "format": FORMAT,
            "tick": int(tick),
            "reason": reason,
            "run_id": run_id,
            "created": time.time(),
            "files": files,
            "mission_sha256": files.get(MISSION),
            **meta,
        }
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True))
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final, sha256_file(final / MANIFEST)


def _confine_member(base: Path, name: str) -> Path:
    """Resolve `name` strictly as a direct child of `base` (no traversal or symlinks out)."""
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise CheckpointError(f"{base}: invalid manifest member {name!r}")
    root = base.resolve()
    fpath = (root / name).resolve()
    if fpath.parent != root:
        raise CheckpointError(f"{base}: manifest member {name!r} escapes checkpoint dir")
    return fpath


def load(path: Path, verify: bool = True) -> dict:
    """The manifest of the checkpoint at `path`, every file hash checked."""
    import tempfile

    from factorio_bot.safepath import SCRATCH_ROOT, UnsafePathError, confined

    try:
        base = confined(path, SCRATCH_ROOT, tempfile.gettempdir())
    except UnsafePathError as exc:
        raise CheckpointError(str(exc)) from exc
    mpath = base / MANIFEST
    if not mpath.exists():
        raise CheckpointError(f"{base} is not a checkpoint (no {MANIFEST})")
    manifest = json.loads(mpath.read_text())
    if manifest.get("format") != FORMAT:
        raise CheckpointError(f"{base}: format {manifest.get('format')!r}, want {FORMAT}")
    if verify:
        for name, digest in manifest.get("files", {}).items():
            fpath = _confine_member(base, name)
            if not fpath.exists():
                raise CheckpointError(f"{base}: {name} is missing")
            if sha256_file(fpath) != digest:
                raise CheckpointError(f"{base}: {name} does not match its manifest hash")
        verify_zip(base / SAVE)
    manifest["path"] = str(base)
    manifest["manifest_sha256"] = sha256_file(mpath)
    return manifest


def scan(job_dir: Path) -> list[dict]:
    """Every complete checkpoint of a job on disk (unverified manifests), oldest first.

    Temporary directories (an interrupted write) are ignored.
    """
    root = Path(job_dir) / "checkpoints"
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.iterdir()):
        if d.name.startswith(".") or not (d / MANIFEST).exists():
            continue
        try:
            out.append(load(d, verify=False))
        except (CheckpointError, json.JSONDecodeError):
            continue
    out.sort(key=lambda m: (m["tick"], m.get("created", 0)))
    return out


def newest_valid(job_dir: Path) -> dict | None:
    """The newest checkpoint of a job whose files all verify (broken ones skipped)."""
    for manifest in reversed(scan(job_dir)):
        try:
            return load(Path(manifest["path"]))
        except CheckpointError:
            continue
    return None


def select_for_deletion(checkpoints: list, keep: int) -> list:
    """Rotation: of `checkpoints` (objects or dicts with tick/reason/milestone, oldest
    first), the ones to delete: everything but the newest `keep` and every
    milestone checkpoint."""

    def get(cp, key):
        return cp.get(key) if isinstance(cp, dict) else getattr(cp, key)

    ordered = sorted(checkpoints, key=lambda cp: get(cp, "tick"))
    newest = ordered[-keep:] if keep > 0 else []
    keep_ids = {id(cp) for cp in newest}
    return [cp for cp in ordered if id(cp) not in keep_ids and get(cp, "reason") != "milestone"]


def delete(path: Path) -> None:
    """Remove a checkpoint directory (the manifest first, so it is never half-valid)."""
    path = Path(path)
    (path / MANIFEST).unlink(missing_ok=True)
    shutil.rmtree(path, ignore_errors=True)
