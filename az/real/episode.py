"""Play one real episode and write ``result.json``: the unit of work of the pool.

    python -m az.real.episode --workdir W --port P --oracle-port O --plan-file plan.json
    python -m az.real.episode --workdir W --port P --oracle-port O --reference
    python -m az.real.episode --workdir W --backend headless --reference
    python -m az.real.episode --workdir W --backend gui --reference

``--backend`` picks the game (live/backend.py): ``lan`` (the default: a pristine server and
the protocol bot), ``headless`` (the real game through the Lua console: fast, tainted) or
``gui`` (the real GUI client on a private display). The episode, its agent and its result
record are the same on all of them; the record names the backend.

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

import numpy as np

from az import guide, macro
from az.real.rig import RigConfig, write_json
from factorio_bot.safepath import SCRATCH_ROOT, confined

MAX_FILLER_WAITS = 12
#: A whole episode is played again when the protocol link, not the game, failed.
MAX_ATTEMPTS = 3
INFRA_MARKERS = (
    "JoinError",
    "ticks never arrived",
    "disconnected while",
    "skip storm",
    "did not run past the actions",
    "unpack requires",  # a torn read of the server's memory (struct.error)
    "too large to convert to C long",
)


def is_infra_failure(failure: str | None) -> bool:
    """Did the episode fail on the bot's connection (a rejoin that never worked, a walk whose
    ticks never came) rather than on anything the plan did?"""
    return bool(failure) and any(m in str(failure) for m in INFRA_MARKERS)


class PlanAgent:
    """Plays a fixed action list; a refused action becomes a 5 s wait (counted)."""

    def __init__(self, actions: list[int]):
        self.actions = list(actions)
        self.i = 0
        self.fillers = 0
        self.skipped = 0
        self.samples: list = []
        self._wait5 = macro.action_id("wait", "", macro.WAIT_SECONDS[0])

    def act(self, out, env) -> int | None:
        if self.i >= len(self.actions):
            return None
        a = self.actions[self.i]
        if out.mask[a]:
            self.i += 1
            self.fillers = 0
            self._record(out, a)
            return a
        if self.fillers >= MAX_FILLER_WAITS:  # it will not become legal: give up on it
            self.i += 1
            self.skipped += 1
            self.fillers = 0
            return self.act(out, env)
        self.fillers += 1
        if not out.mask[self._wait5]:
            return None
        self._record(out, self._wait5)  # every executed move has a sample (aligned returns)
        return self._wait5

    def _record(self, out, action: int) -> None:
        from az.real.agent import Sample

        pi = np.zeros(macro.N_ACTIONS, dtype=np.float32)
        pi[action] = 1.0
        self.samples.append(Sample(out.features.copy(), pi, action, 0.0))


def run_episode(
    env,
    agent,
    *,
    log=print,
    shard_dir: Path | None = None,
    name: str = "ep",
    time_scale: float = 1.0,
) -> dict:
    """Reset, let `agent` act until done or it stops, close the env; the result record.

    With `shard_dir` and an agent that records ``samples`` (az/real/agent.SearchAgent), the
    samples are written there as a replay shard whose value targets are the REAL returns."""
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
            "backend": env.backend.info.kind,
            "pristine": env.backend.info.pristine,
            "speed": env.backend.info.speed,
            "audit": env.backend.audit(),
            "wall_s": round(time.time() - wall0, 1),
            "game_s_end": world.time,
        }
        samples = getattr(agent, "samples", None)
        result["shard"] = None
        if shard_dir is not None and samples and env.trace:
            from az import replay
            from az.real import agent as agent_mod

            values = agent_mod.real_returns(env.trace, bool(result["ok"]), time_scale)
            f, p, v = agent_mod.samples_arrays(samples, values)
            path = replay.write_shard(Path(shard_dir), name, f, p, v)
            result["shard"] = str(path) if path else None
    finally:
        env.close()
    return result


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv: list[str] | None = None, rig_factory=None) -> int:
    from az import sites
    from az import world as world_mod
    from az.real.env import EnvConfig, RealEnv, rig_factory_for
    from live.backend import KINDS

    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument(
        "--backend",
        choices=[k for k in KINDS if k != "sim"],
        default="lan",
        help="the game to play on (live/backend.py); lan is the pristine server + protocol bot",
    )
    ap.add_argument("--root", type=Path, help="lan: holds base/, map/, state-offsets.json")
    ap.add_argument("--port", type=int, help="lan: the server's port")
    ap.add_argument("--oracle-port", type=int, help="lan: the research oracle's port")
    ap.add_argument("--rcon-port", type=int)
    ap.add_argument("--speed", type=float, help="game.speed (RCON): marks the episode non-pristine")
    ap.add_argument("--seed", type=int, default=424242)
    ap.add_argument("--plan-file", type=Path)
    ap.add_argument("--reference", action="store_true", help="play az/guide.py's reference plan")
    ap.add_argument("--net", type=Path, help="search with this numpy net (.npz) instead")
    ap.add_argument("--residual", type=Path, help="the surrogate's fitted correction (json)")
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--noise", action="store_true", help="root noise + temperature (collection)")
    ap.add_argument(
        "--guide-bonus", type=float, default=0.0, help="root prior toward the reference"
    )
    ap.add_argument("--temp-moves", type=int, default=15, help="moves sampled at --temp-high")
    ap.add_argument("--temp-high", type=float, default=1.0)
    ap.add_argument("--dirichlet-frac", type=float, default=0.25)
    ap.add_argument("--seed-agent", type=int, default=0)
    ap.add_argument("--shard-dir", type=Path, help="write the real-return replay shard here")
    ap.add_argument("--name", default="ep")
    ap.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="multiply the shard's value targets (fast-mode seconds -> pristine seconds)",
    )
    ap.add_argument("--max-game-s", type=float, default=3000.0, help="cut an episode off here")
    args = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _interrupt)
    if args.backend == "lan" and None in (args.root, args.port, args.oracle_port):
        ap.error("the lan backend needs --root, --port and --oracle-port")
    workdir = confined(args.workdir, SCRATCH_ROOT)
    # only the LAN rig reads the root and the ports; the other backends own their trees
    root = confined(args.root, SCRATCH_ROOT) if args.root else workdir
    actions: list[int] | None = None
    if args.reference:
        actions = guide.reference_actions()
    elif args.plan_file:
        actions = [
            int(a)
            for a in json.loads(confined(args.plan_file, SCRATCH_ROOT).read_text())["actions"]
        ]
    elif not args.net:
        ap.error("give --reference, --plan-file or --net")
    workdir.mkdir(parents=True, exist_ok=True)
    logfile = workdir / "episode.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with logfile.open("a") as fh:
            fh.write(line + "\n")

    # the sites of the seed being played: the fixture map's sites sent every other seed's
    # first `clear` to a tree that stands on seed 424242 only
    try:
        terrain = world_mod.seed_map(
            args.seed, root if args.backend == "lan" else None, log, args.oracle_port
        )
    except ValueError as exc:
        # what ap.error() does, spelled out so that this path visibly ends here
        ap.print_usage(sys.stderr)
        print(f"{ap.prog}: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    site_plan = sites.plan_sites(terrain)
    shard_dir = confined(args.shard_dir, SCRATCH_ROOT) if args.shard_dir else None

    def make_agent():
        if actions is not None:
            return PlanAgent(actions)
        from az.real.agent import SearchAgent, SearchSettings
        from az.real.surrogate import Residual
        from live.azinfer import Net

        net = Net.from_npz(confined(args.net, SCRATCH_ROOT))
        residual = Residual.load(confined(args.residual, SCRATCH_ROOT)) if args.residual else None
        return SearchAgent(
            site_plan,
            net.evaluator,
            residual or Residual(),
            SearchSettings(
                sims=args.sims,
                noise=args.noise,
                temp_moves=args.temp_moves if args.noise else 0,
                temp_high=args.temp_high,
                dirichlet_frac=args.dirichlet_frac,
                guide_bonus=args.guide_bonus,
            ),
            seed=args.seed_agent,
        )

    infra: list[str] = []
    result = None
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            cfg = EnvConfig(
                RigConfig(
                    workdir=workdir if attempt == 1 else workdir / f"retry{attempt}",
                    port=args.port or 0,
                    oracle_port=args.oracle_port or 0,
                    root=root,
                    seed=args.seed,
                    speed=args.speed,
                    rcon_port=args.rcon_port,
                    log=log,
                )
            )
            env = RealEnv(cfg, site_plan, rig_factory=rig_factory or rig_factory_for(args.backend))
            env.cfg.max_game_s = args.max_game_s
            result = run_episode(
                env,
                make_agent(),
                log=log,
                shard_dir=shard_dir,
                name=args.name,
                time_scale=args.time_scale,
            )
            if result["ok"] or not is_infra_failure(result["failure"]):
                break
            infra.append(str(result["failure"]))
            log(f"[episode] transport failure, playing again: {result['failure']}")
    except KeyboardInterrupt:
        log("[episode] interrupted")
        return 130
    except Exception as exc:  # recorded, not swallowed: the pool marks the job failed
        log(f"[episode] failed: {type(exc).__name__}: {exc}")
        write_json(workdir / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
        return 1
    result["attempts"] = len(infra) + 1
    result["infra_failures"] = infra
    write_json(workdir / "result.json", result)
    log(f"[episode] done ok={result['ok']} goal={result['goal_time_s']} wall={result['wall_s']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
