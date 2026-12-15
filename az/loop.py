"""The AlphaZero-style iteration: self-play -> train -> evaluate -> promote or keep.

    python -m az.loop --root ~/.hermes/cache/scratch/fbot-az/run1 --iterations 8

Iteration 0 is guided: workers roll out the scripted reference plan with random
deviations (az/guide.py), the net is behaviour-cloned on the guide's action and the
guided time-to-go, and that net is the first incumbent. Every later iteration
searches with the incumbent (plus a PUCT bonus on the guide's next action that decays
with the iteration), trains a candidate on the newest replay, and evaluates it
against the incumbent on a fixed seed set by mean game time to the milestone. The
candidate is promoted only if it is better by ``--margin``; otherwise it is dropped.

Needs torch (the ROCm build for the GPU; CPU works). Self-play workers are spawned
processes that import numpy only.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from az import macro, replay, selfplay, train
from live.azinfer import NetConfig

SCRATCH = Path.home() / ".hermes" / "cache" / "scratch" / "fbot-az"


@dataclass(frozen=True)
class LoopConfig:
    root: str = str(SCRATCH / "run1")
    iterations: int = 6
    workers: int = 16
    episodes: int = 96  # self-play episodes per iteration
    bc_episodes: int = 96  # perturbed guide episodes at iteration 0
    sims: int = 64
    temp_moves: int = 20
    dirichlet_frac: float = 0.25
    keep_best: float = 1.0  # train on this best fraction of each worker's episodes
    eval_sims: int = 64
    eval_seeds: int = 16
    margin: float = 0.01  # promote only if mean time improves by this fraction
    guide_bonus0: float = 0.5
    guide_decay: float = 0.5
    width: int = 256
    blocks: int = 3
    bc_steps: int = 1500
    steps: int = 600
    window: int = 3  # replay iterations in the training window
    device: str = "auto"
    seed: int = 0


EVAL_SEED0 = 10_000
LOOP_FIELDS = [
    "iteration",
    "guide_bonus",
    "selfplay_mean_s",
    "selfplay_best_s",
    "selfplay_reached",
    "samples",
    "policy_loss",
    "value_loss",
    "val_policy_loss",
    "val_value_loss",
    "cand_eval_mean_s",
    "cand_eval_best_s",
    "cand_eval_reached",
    "inc_eval_mean_s",
    "promoted",
    "selfplay_seconds",
    "train_seconds",
    "eval_seconds",
]


def run_pool(pool, fn, tasks):
    return list(pool.map(fn, tasks))


def split_tasks(base: dict, n_workers: int, episodes: int, seed: int) -> list[dict]:
    per = max(1, episodes // n_workers)
    return [
        {**base, "episodes": per, "worker": w, "seed": seed * 1000 + w} for w in range(n_workers)
    ]


def evaluate(pool, net: str | None, cfg: LoopConfig, sims: int) -> dict:
    """Greedy MCTS episodes on the fixed seed set (same seeds for every net compared)."""
    sp = selfplay.SelfPlayConfig(n_sims=sims, temp_moves=0, guide_bonus=0.0)
    tasks = [
        {"cfg": asdict(sp), "net": net, "seed": EVAL_SEED0 + i, "episodes": 1, "worker": i}
        for i in range(cfg.eval_seeds)
    ]
    res = run_pool(pool, selfplay.run_worker, tasks)
    times = [r["times"][0] for r in res]
    best = min(res, key=lambda r: r["best_time"])
    return {
        "mean": statistics.fmean(times),
        "best": best["best_time"],
        "reached": sum(r["reached"][0] for r in res) / len(res),
        "best_actions": best["best_actions"],
        "times": times,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    defaults = LoopConfig()
    for name, val in asdict(defaults).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(val), default=val)
    cfg = LoopConfig(**{k.replace("-", "_"): v for k, v in vars(ap.parse_args(argv)).items()})
    return run(cfg)


def single_thread_workers() -> None:
    """Spawned workers inherit this environment: one BLAS thread each, so 16 of them do not
    fight over 20 cores (measured: load average 65 and 5x slower self-play without it)."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def run(cfg: LoopConfig) -> int:
    import torch

    from az.model import AZNet

    root = Path(cfg.root)
    rep, ckpt = root / "replay", root / "ckpt"
    for d in (rep, ckpt):
        d.mkdir(parents=True, exist_ok=True)
    if not replay.disk_ok(root):
        print("less than 6 GiB free: refusing to start", file=sys.stderr)
        return 2
    (root / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    log = replay.CsvLog(root / "loop.csv", LOOP_FIELDS)
    tlog = replay.CsvLog(root / "train.csv", train.TRAIN_FIELDS)
    device = train.pick_device(cfg.device)
    print(f"device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")
    net_cfg = NetConfig(
        n_in=macro.N_FEATURES, n_actions=macro.N_ACTIONS, width=cfg.width, n_blocks=cfg.blocks
    )
    torch.manual_seed(cfg.seed)
    incumbent = AZNet(net_cfg)
    tcfg = train.TrainConfig(steps=cfg.steps, seed=cfg.seed)
    single_thread_workers()
    ctx = mp.get_context("spawn")
    best = {"time": float("inf"), "actions": [], "where": ""}

    def note(time_s: float, actions: list[int], where: str) -> None:
        if time_s < best["time"]:
            best.update(time=time_s, actions=list(actions), where=where)
            (root / "best_plan.json").write_text(json.dumps(best))

    with ProcessPoolExecutor(cfg.workers, mp_context=ctx) as pool:
        # -- iteration 0: behaviour cloning on the guide ---------------------------
        t0 = time.time()
        run_pool(
            pool,
            selfplay.bc_worker,
            split_tasks({"replay": str(rep), "iteration": 0}, cfg.workers, cfg.bc_episodes, 1),
        )
        feats, pi, val = replay.load_window(rep)
        print(f"iteration 0: {len(feats)} behaviour-cloning samples in {time.time() - t0:.0f}s")
        m = train.train(
            incumbent, feats, pi, val, replace(tcfg, steps=cfg.bc_steps), device, tlog, "bc"
        )
        inc_npz = train.save(incumbent, ckpt, "net0", {"iteration": 0})
        ev = evaluate(pool, str(inc_npz), cfg, cfg.eval_sims)
        note(ev["best"], ev["best_actions"], "eval-it0")
        log.row(
            iteration=0,
            samples=len(feats),
            policy_loss=m["policy_loss"],
            value_loss=m["value_loss"],
            val_policy_loss=m.get("val_policy_loss", ""),
            val_value_loss=m.get("val_value_loss", ""),
            inc_eval_mean_s=round(ev["mean"], 1),
            cand_eval_mean_s=round(ev["mean"], 1),
            cand_eval_best_s=round(ev["best"], 1),
            cand_eval_reached=ev["reached"],
            promoted=1,
            train_seconds=round(m["train_seconds"], 1),
        )
        print(
            f"  net0 eval: mean {ev['mean']:.0f}s best {ev['best']:.0f}s "
            f"reached {ev['reached']:.0%}"
        )
        inc_eval = ev

        # -- the loop ------------------------------------------------------------------
        for it in range(1, cfg.iterations + 1):
            bonus = cfg.guide_bonus0 * cfg.guide_decay ** (it - 1)
            sp = selfplay.SelfPlayConfig(
                n_sims=cfg.sims,
                temp_moves=cfg.temp_moves,
                dirichlet_frac=cfg.dirichlet_frac,
                guide_bonus=bonus if bonus > 0.02 else 0,
            )
            t0 = time.time()
            res = run_pool(
                pool,
                selfplay.run_worker,
                split_tasks(
                    {
                        "cfg": asdict(sp),
                        "net": str(inc_npz),
                        "replay": str(rep),
                        "iteration": it,
                        "keep_best": cfg.keep_best,
                    },
                    cfg.workers,
                    cfg.episodes,
                    it + 1,
                ),
            )
            times = [t for r in res for t in r["times"]]
            reached = [x for r in res for x in r["reached"]]
            top = min(res, key=lambda r: r["best_time"])
            note(top["best_time"], top["best_actions"], f"selfplay-it{it}")
            sp_s = time.time() - t0
            replay.enforce_cap(rep)
            feats, pi, val = replay.load_window(rep, last=cfg.window * cfg.workers + 1)
            cand = copy.deepcopy(incumbent)
            m = train.train(
                cand, feats, pi, val, replace(tcfg, seed=cfg.seed + it), device, tlog, f"it{it}"
            )
            cand_npz = train.save(cand, ckpt, f"cand{it}", {"iteration": it})
            t1 = time.time()
            ev = evaluate(pool, str(cand_npz), cfg, cfg.eval_sims)
            note(ev["best"], ev["best_actions"], f"eval-it{it}")
            promoted = (
                ev["mean"] < inc_eval["mean"] * (1.0 - cfg.margin)
                and ev["reached"] >= (inc_eval["reached"])
            )
            if promoted:
                incumbent, inc_eval = cand, ev
                inc_npz = train.save(incumbent, ckpt, "incumbent", {"iteration": it})
            log.row(
                iteration=it,
                guide_bonus=round(sp.guide_bonus, 3),
                selfplay_mean_s=round(statistics.fmean(times), 1),
                selfplay_best_s=round(min(times), 1),
                selfplay_reached=round(sum(reached) / len(reached), 3),
                samples=len(feats),
                policy_loss=m["policy_loss"],
                value_loss=m["value_loss"],
                val_policy_loss=m.get("val_policy_loss", ""),
                val_value_loss=m.get("val_value_loss", ""),
                cand_eval_mean_s=round(ev["mean"], 1),
                cand_eval_best_s=round(ev["best"], 1),
                cand_eval_reached=ev["reached"],
                inc_eval_mean_s=round(inc_eval["mean"], 1),
                promoted=int(promoted),
                selfplay_seconds=round(sp_s, 1),
                train_seconds=round(m["train_seconds"], 1),
                eval_seconds=round(time.time() - t1, 1),
            )
            print(
                f"iteration {it}: selfplay mean {statistics.fmean(times):.0f}s "
                f"(best {min(times):.0f}s, reached {sum(reached) / len(reached):.0%}); "
                f"candidate eval mean {ev['mean']:.0f}s vs incumbent "
                f"{(inc_eval['mean'] if not promoted else ev['mean']):.0f}s -> "
                f"{'PROMOTED' if promoted else 'kept'}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
    n_best = len(best["actions"])
    print(f"best macro-world plan: {best['time']:.0f}s ({best['where']}), {n_best} actions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
