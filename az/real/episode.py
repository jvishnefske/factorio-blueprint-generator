"""Play one real episode and write ``result.json``: the unit of work of the pool.

    python -m az.real.episode --workdir W --port P --oracle-port O --plan-file plan.json
    python -m az.real.episode --workdir W --port P --oracle-port O --reference

``--plan-file`` holds ``{"actions": [ids]}``: a fixed macro plan (a baseline, or a candidate
plan found by search). The agent plays it closed-loop: an action the real mask refuses is
replaced by a short wait (counted) until it is legal. Learned agents live in az/real/loop.py
and use the same ``run_episode``.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

from az import guide, macro
from az.real.rig import RigConfig, write_json
from factorio_bot.safepath import SCRATCH_ROOT, confined

MAX_FILLER_WAITS = 12


class PlanAgent:
    """Plays a fixed action list; a refused action becomes a 5 s wait (counted)."""

    def __init__(self, actions: list[int]):
        self.actions = list(actions)
        self.i = 0
        self.fillers = 0
        self.skipped = 0
        self._wait5 = macro.action_id("wait", "", macro.WAIT_SECONDS[0])

    def act(self, out, env) -> int | None:
        if self.i >= len(self.actions):
            return None
        a = self.actions[self.i]
        if out.mask[a]:
            self.i += 1
            self.fillers = 0
            return a
        if self.fillers >= MAX_FILLER_WAITS:  # it will not become legal: give up on it
            self.i += 1
            self.skipped += 1
            self.fillers = 0
            return self.act(out, env)
        self.fillers += 1
        return self._wait5 if out.mask[self._wait5] else None


def run_episode(env, agent, *, log=print) -> dict:
    """Reset, let `agent` act until done or it stops, close the env; the result record."""
    wall0 = time.time()
    out = env.reset()
    reset_info = out.info
    done = False
    total = 0.0
    try:
        while not done:
            a = agent.act(out, env)
            if a is None:
                break
            out = env.step(a)
            total += out.reward
            done = out.done
            log(
                f"[episode] {out.info.get('label')} dt={out.info.get('dt_real')} "
                f"ok={out.info.get('ok')} t={out.info.get('t1')}"
            )
        goal = env.ex.goal_reached if env.ex is not None else False
        world = env.world
        result = {
            "ok": bool(done and goal),
            "goal_time_s": world.research_done_at and max(world.research_done_at.values()),
            "goal_reached": goal,
            "return": total,
            "moves": len(env.trace),
            "recoveries": env.recoveries,
            "bracket": {k: list(v) for k, v in world.research_bracket.items()},
            "failure": next((t["failure"] for t in env.trace if t["failure"]), None),
            "trace": env.trace,
            "reset": reset_info,
            "pristine": env.rig.pristine,
            "speed": env.rig.cfg.speed,
            "audit": env.rig.audit(),
            "wall_s": round(time.time() - wall0, 1),
            "game_s_end": world.time,
        }
    finally:
        env.close()
    return result


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    from az import sites
    from az import world as world_mod
    from az.real.env import EnvConfig, RealEnv

    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument(
        "--root", type=Path, required=True, help="holds base/, map/, state-offsets.json"
    )
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--oracle-port", type=int, required=True)
    ap.add_argument("--rcon-port", type=int)
    ap.add_argument("--speed", type=float, help="game.speed (RCON): marks the episode non-pristine")
    ap.add_argument("--seed", type=int, default=424242)
    ap.add_argument("--plan-file", type=Path)
    ap.add_argument("--reference", action="store_true", help="play az/guide.py's reference plan")
    args = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _interrupt)
    workdir = confined(args.workdir, SCRATCH_ROOT)
    root = confined(args.root, SCRATCH_ROOT)
    if args.reference:
        actions = guide.reference_actions()
    elif args.plan_file:
        actions = [
            int(a)
            for a in json.loads(confined(args.plan_file, SCRATCH_ROOT).read_text())["actions"]
        ]
    else:
        ap.error("give --reference or --plan-file")
    workdir.mkdir(parents=True, exist_ok=True)
    logfile = workdir / "episode.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with logfile.open("a") as fh:
            fh.write(line + "\n")

    cfg = EnvConfig(
        RigConfig(
            workdir=workdir,
            port=args.port,
            oracle_port=args.oracle_port,
            root=root,
            seed=args.seed,
            speed=args.speed,
            rcon_port=args.rcon_port,
            log=log,
        )
    )
    env = RealEnv(cfg, sites.plan_sites(world_mod.real_map(True)))
    try:
        result = run_episode(env, PlanAgent(actions), log=log)
    except KeyboardInterrupt:
        log("[episode] interrupted")
        return 130
    except Exception as exc:  # recorded, not swallowed: the pool marks the job failed
        log(f"[episode] failed: {type(exc).__name__}: {exc}")
        write_json(workdir / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
        return 1
    write_json(workdir / "result.json", result)
    log(f"[episode] done ok={result['ok']} goal={result['goal_time_s']} wall={result['wall_s']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
