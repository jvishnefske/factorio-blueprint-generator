"""``python -m live.orch``: submit and steer jobs, watch the orchestrator.

    live.orch [--root DIR] submit SPEC.json [--priority N] [--name X]
    live.orch submit --kind mission --mission PATH [--through M2 | --milestones M1,M2]
                     [--priority N] [--name X] [--ticks N] [--wall S]
                     [--max-preemptions N] [--start-from CKPT]
    live.orch submit --kind rollout --entry mod:fn [--args JSON] ...
    live.orch status [--all] [--json]
    live.orch tail JOB [-n N] [-f]
    live.orch events [JOB] [-n N] [--json]
    live.orch results [--out FILE]
    live.orch pause|resume|cancel JOB
    live.orch reprioritise JOB N          (or reprioritize)
    live.orch drain [--cancel]
    live.orch daemon [--slots N] [--http PORT] [--lan]
    live.orch config [--json]
    live.orch checkpoints JOB

JOB is a job id or a job name (the newest job of that name). The root defaults
to ``$FBOT_ORCH_ROOT``, else the headless backend's tree (spec.orch_root()).

Exit codes: 0 ok, 1 a request the state refuses (unknown job, finished job),
2 a bad command line or job spec.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from live.orch import db as D
from live.orch import protocol as P
from live.orch import report as R
from live.orch import spec as S


class UsageError(Exception):
    """A bad command line or spec: exit 2."""


# -- submit -------------------------------------------------------------------


def _spec_from_flags(a: argparse.Namespace) -> dict:
    spec: dict = {"kind": a.kind}
    if a.mission is not None:
        spec["mission"] = a.mission
    if a.through is not None and a.milestones is not None:
        raise UsageError("give --through or --milestones, not both")
    if a.through is not None:
        spec["through"] = a.through
    if a.milestones is not None:
        spec["milestones"] = [m.strip() for m in a.milestones.split(",") if m.strip()]
    if a.entry is not None:
        spec["entry"] = a.entry
    if a.args is not None:
        try:
            spec["args"] = json.loads(a.args)
        except json.JSONDecodeError as e:
            raise UsageError(f"--args is not JSON: {e}") from None
    budget = {}
    if a.ticks is not None:
        budget["ticks"] = a.ticks
    if a.wall is not None:
        budget["wall"] = a.wall
    if budget:
        spec["budget"] = budget
    if a.max_preemptions is not None:
        spec["max_preemptions"] = a.max_preemptions
    if a.start_from is not None:
        spec["start_from"] = a.start_from
    return spec


def _flag_only(a: argparse.Namespace) -> list[str]:
    names = ("kind", "mission", "through", "milestones", "entry", "args", "ticks", "wall")
    names += ("max_preemptions", "start_from")
    return [f"--{n.replace('_', '-')}" for n in names if getattr(a, n) is not None]


def cmd_submit(a: argparse.Namespace, root: Path) -> int:
    if a.spec_file is not None:
        if _flag_only(a):
            raise UsageError(f"a spec file excludes {', '.join(_flag_only(a))}")
        try:
            raw = json.loads(Path(a.spec_file).read_text())
        except OSError as e:
            raise UsageError(f"cannot read {a.spec_file}: {e.strerror}") from None
        except json.JSONDecodeError as e:
            raise UsageError(f"{a.spec_file} is not JSON: {e}") from None
    elif a.kind is not None:
        raw = _spec_from_flags(a)
    else:
        raise UsageError("submit needs SPEC.json or --kind")
    if isinstance(raw, dict):
        if a.priority is not None:
            raw["priority"] = a.priority
        if a.name is not None:
            raw["name"] = a.name
    try:
        spec = S.validate(raw)
    except S.SpecError as e:
        raise UsageError(str(e)) from None
    name = spec.get("name")
    if name is not None and (not isinstance(name, str) or not name or name.isdigit()):
        raise UsageError("a job name is a non-empty string, not all digits (ids are)")
    db = D.open_db(root)
    try:
        if name is None:
            row = db.conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM jobs").fetchone()
            name = f"{spec['kind']}-{row[0]}"
            spec["name"] = name
        job_id = db.submit(
            name=name,
            kind=spec["kind"],
            spec=spec,
            priority=spec["priority"],
            max_preemptions=spec["max_preemptions"],
            job_dir_root=root / "jobs",
        )
    finally:
        db.close()
    print(job_id)
    return 0


# -- watching -------------------------------------------------------------------


def _slots_total(root: Path) -> int | None:
    try:
        return S.Config.load(root).slots
    except (S.SpecError, ValueError, OSError):
        return None


def cmd_status(a: argparse.Namespace, root: Path) -> int:
    db = D.open_db(root)
    try:
        doc = R.status_doc(db, _slots_total(root), all_jobs=a.all)
    finally:
        db.close()
    if a.json:
        print(json.dumps(doc, indent=1, sort_keys=True))
        return 0
    print(R.header_line(doc["daemon"]))
    if doc["jobs"]:
        print(R.status_table(doc["jobs"]))
    else:
        print("no jobs")
    return 0


def tail_lines(path: Path, n: int) -> list[str]:
    """The last `n` lines of a file (reading backwards, so big logs are cheap)."""
    if n <= 0 or not path.exists():
        return []
    block = 65536
    with path.open("rb") as fh:
        fh.seek(0, 2)
        end = fh.tell()
        data = b""
        pos = end
        while pos > 0 and data.count(b"\n") <= n:
            step = min(block, pos)
            pos -= step
            fh.seek(pos)
            data = fh.read(step) + data
    lines = data.decode("utf-8", "replace").splitlines()
    return lines[-n:]


def _newest_run(db: D.DB, job_id: int) -> D.Run | None:
    runs = db.runs(job_id=job_id)
    return runs[-1] if runs else None


def follow(
    db: D.DB,
    job_id: int,
    n: int = 20,
    out=None,
    sleep=time.sleep,
    poll: float = 0.5,
    max_polls: int | None = None,
    idle_polls: int = 2,
) -> int:
    """Print the newest run's log tail, then what is appended to it.

    Switches to a newer run's log when the job is resumed. Stops on Ctrl-C, after
    `max_polls` polls (tests), or once the job is terminal and its log has not
    grown for `idle_polls` polls in a row.
    """
    out = out or sys.stdout
    run_id = None
    path: Path | None = None
    offset = 0
    idle = 0
    polls = 0
    try:
        while True:
            run = _newest_run(db, job_id)
            if run is not None and run.id != run_id:
                if run_id is not None:
                    out.write(f"--- run {run.id} (attempt {run.attempt}) ---\n")
                    offset = 0
                else:
                    for line in tail_lines(Path(run.run_dir) / P.LOG, n):
                        out.write(line + "\n")
                    log = Path(run.run_dir) / P.LOG
                    offset = log.stat().st_size if log.exists() else 0
                run_id, path = run.id, Path(run.run_dir) / P.LOG
            grew = False
            if path is not None and path.exists() and path.stat().st_size > offset:
                with path.open("rb") as fh:
                    fh.seek(offset)
                    data = fh.read()
                offset += len(data)
                out.write(data.decode("utf-8", "replace"))
                grew = True
            out.flush()
            if grew:
                idle = 0
            elif db.job(job_id).state in D.TERMINAL:
                idle += 1
                if idle >= idle_polls:
                    return 0
            polls += 1
            if max_polls is not None and polls >= max_polls:
                return 0
            sleep(poll)
    except KeyboardInterrupt:
        return 0


def cmd_tail(a: argparse.Namespace, root: Path) -> int:
    db = D.open_db(root)
    try:
        job = db.find_job(a.job)
        if a.follow:
            return follow(db, job.id, a.n)
        run = _newest_run(db, job.id)
        if run is None:
            print(f"job {job.id} ({job.name}) has not run yet", file=sys.stderr)
            return 1
        for line in tail_lines(Path(run.run_dir) / P.LOG, a.n):
            print(line)
        return 0
    finally:
        db.close()


def cmd_events(a: argparse.Namespace, root: Path) -> int:
    db = D.open_db(root)
    try:
        job_id = db.find_job(a.job).id if a.job is not None else None
        evs = R.last_events(db, job_id, a.n)
    finally:
        db.close()
    for ev in evs:
        print(json.dumps(ev, sort_keys=True) if a.json else R.event_line(ev))
    return 0


def cmd_results(a: argparse.Namespace, root: Path) -> int:
    db = D.open_db(root)
    try:
        text = R.results_csv(R.result_rows(db))
    finally:
        db.close()
    if a.out:
        Path(a.out).write_text(text)
        print(f"wrote {a.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


def cmd_checkpoints(a: argparse.Namespace, root: Path) -> int:
    db = D.open_db(root)
    try:
        job = db.find_job(a.job)
        cps = db.checkpoints(job.id, include_deleted=True)
    finally:
        db.close()
    if not cps:
        print(f"job {job.id} ({job.name}) has no checkpoints")
        return 0
    rows = [
        [str(c.id), str(c.tick), c.reason, c.milestone or "", c.path, R.iso(c.deleted)] for c in cps
    ]
    print(R.format_table(["id", "tick", "reason", "milestone", "path", "deleted"], rows))
    return 0


# -- steering -------------------------------------------------------------------


def cmd_request(a: argparse.Namespace, root: Path) -> int:
    db = D.open_db(root)
    try:
        job = db.find_job(a.job)
        db.request(job.id, a.cmd)
    finally:
        db.close()
    print(f"job {job.id} ({job.name}): {a.cmd} requested")
    return 0


def cmd_reprioritise(a: argparse.Namespace, root: Path) -> int:
    db = D.open_db(root)
    try:
        job = db.find_job(a.job)
        db.reprioritise(job.id, a.priority)
    finally:
        db.close()
    print(f"job {job.id} ({job.name}): priority {job.priority} -> {a.priority}")
    return 0


def cmd_drain(a: argparse.Namespace, root: Path) -> int:
    db = D.open_db(root)
    try:
        db.put(R.KV_DRAIN, None if a.cancel else "1")
    finally:
        db.close()
    if a.cancel:
        print("drain cancelled")
    else:
        print("drain requested: the daemon will checkpoint every running job and stop")
    return 0


def cmd_daemon(a: argparse.Namespace, root: Path) -> int:
    if a.lan and a.http is None:
        raise UsageError("--lan needs --http PORT")
    try:
        cfg = S.Config.load(root, slots=a.slots)
    except S.SpecError as e:
        raise UsageError(str(e)) from None
    from live.orch.daemon import run_daemon

    return run_daemon(root, cfg, http_port=a.http, lan=a.lan)


def cmd_config(a: argparse.Namespace, root: Path) -> int:
    try:
        cfg = S.Config.load(root).as_dict()
    except S.SpecError as e:
        raise UsageError(str(e)) from None
    if a.json:
        print(json.dumps(cfg, indent=1, sort_keys=True))
    else:
        for key, val in cfg.items():
            print(f"{key} = {val!r}")
    return 0


# -- parser ---------------------------------------------------------------------


def _priority(text: str) -> int:
    try:
        val = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if not 0 <= val <= 9:
        raise argparse.ArgumentTypeError(f"priority is 0-9 (got {val})")
    return val


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="live.orch", description=__doc__.split("\n")[0])
    p.add_argument("--root", type=Path, help="orchestrator root (default $FBOT_ORCH_ROOT)")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    s = sub.add_parser("submit", help="submit a job")
    s.add_argument("spec_file", nargs="?", metavar="SPEC.json")
    s.add_argument("--priority", type=_priority)
    s.add_argument("--name")
    s.add_argument("--kind", help="mission | trace | rollout")
    s.add_argument("--mission", help="compiled mission JSON")
    s.add_argument("--through", help="run up to and including this milestone")
    s.add_argument("--milestones", help="comma-separated milestones to run")
    s.add_argument("--entry", help="rollout entry point module:function")
    s.add_argument("--args", help="rollout args (a JSON object)")
    s.add_argument("--ticks", type=int, help="game tick budget")
    s.add_argument("--wall", type=float, help="wall-clock budget (seconds)")
    s.add_argument("--max-preemptions", type=int)
    s.add_argument("--start-from", help="checkpoint directory to start from")
    s.set_defaults(func=cmd_submit)

    s = sub.add_parser("status", help="jobs, slots and the daemon")
    s.add_argument("--all", action="store_true", help="every job, not just recent ones")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("tail", help="the newest run's worker.log")
    s.add_argument("job")
    s.add_argument("-n", type=int, default=20)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(func=cmd_tail)

    s = sub.add_parser("events", help="the event log")
    s.add_argument("job", nargs="?")
    s.add_argument("-n", type=int, default=50)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_events)

    s = sub.add_parser("results", help="CSV of finished jobs")
    s.add_argument("--out", help="write to FILE instead of stdout")
    s.set_defaults(func=cmd_results)

    for what in D.REQUESTS:
        s = sub.add_parser(what, help=f"ask the daemon to {what} a job")
        s.add_argument("job")
        s.set_defaults(func=cmd_request)

    s = sub.add_parser("reprioritise", aliases=["reprioritize"], help="change a job's priority")
    s.add_argument("job")
    s.add_argument("priority", type=_priority)
    s.set_defaults(func=cmd_reprioritise)

    s = sub.add_parser("drain", help="checkpoint everything and stop the daemon")
    s.add_argument("--cancel", action="store_true", help="withdraw a drain request")
    s.set_defaults(func=cmd_drain)

    s = sub.add_parser("daemon", help="run the scheduler daemon (foreground)")
    s.add_argument("--slots", type=int)
    s.add_argument("--http", type=int, metavar="PORT", help="serve a status page")
    s.add_argument("--lan", action="store_true", help="bind the page to 0.0.0.0")
    s.set_defaults(func=cmd_daemon)

    s = sub.add_parser("config", help="the effective config")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_config)

    s = sub.add_parser("checkpoints", help="a job's checkpoints")
    s.add_argument("job")
    s.set_defaults(func=cmd_checkpoints)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    root = Path(a.root).expanduser().resolve() if a.root else S.orch_root()
    try:
        return a.func(a, root)
    except UsageError as e:
        print(f"live.orch {a.cmd}: {e}", file=sys.stderr)
        return 2
    except D.DBError as e:
        print(f"live.orch {a.cmd}: {e}", file=sys.stderr)
        return 1
