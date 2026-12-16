"""The real-game learning loop (docs/AZ-REAL.md): search in the surrogate, act on the real
server, learn from real returns, promote only on a real paired win.

    python -m az.real.loop --root ROOT --lan-root LAN --iterations 5 [--speed 8]

Stages (every one restartable: episode ids are in the ledger, checkpoints on disk):

0. bootstrap: play the scripted reference plan for real, fit the surrogate's correction on
   its trace, behaviour-clone net0 on the reference's REAL samples plus guide play in the
   corrected surrogate (the only way to get a net whose search is not blind);
1. collect: episodes with the incumbent net, PUCT in the corrected surrogate, executed on
   real servers; samples get REAL returns as value targets;
2. refit the surrogate's correction on every real transition so far;
3. train a candidate (Adam, warm start) on the real shards;
4. evaluate: the candidate and the incumbent each play the same number of REAL episodes,
   paired side by side (same start, same machine load); promote only on a significant
   paired win (az/real/stats.py); every row of the curve is in real game seconds.

The surrogate is never the evaluator and never a promotion gate.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from az import replay, train
from az.real import jobs, learn, pool, surrogate
from az.real.ledger import Ledger
from factorio_bot.safepath import SCRATCH_ROOT, confined


@dataclass
class LoopConfig:
    root: str = ""
    lan_root: str = ""
    workers: int = 4
    iterations: int = 5
    ref_episodes: int = 2
    collect: int = 8
    eval_pairs: int = 6
    sims: int = 64
    guide_bonus: float = 0.5  # collection only: prior weight on the reference plan's action
    temp_moves: int = 6  # collection: moves sampled from the visit counts (then greedy)
    temp_high: float = 0.6
    dirichlet_frac: float = 0.15
    speed: float = 0.0  # collection/bootstrap: 0 = pristine; > 1 = game.speed (non-pristine)
    eval_speed: float = 0.0  # evaluation and confirmation: 0 = pristine (the default)
    time_scale: float = 1.0  # fast-mode collection seconds -> pristine seconds in value targets
    fit_fast: bool = False  # also fit the surrogate's correction on fast-mode traces
    alpha: float = 0.05
    min_gain_s: float = 2.0
    steps: int = 400
    bc_episodes: int = 200
    bc_steps: int = 600
    width: int = 256
    blocks: int = 3
    device: str = "auto"
    seed: int = 0
    stop_after_h: float = 0.0  # 0 = no wall-clock limit
    confirm_pairs: int = 0  # final PRISTINE pairs: the incumbent against the reference plan

    @property
    def game_speed(self) -> float | None:
        return self.speed if self.speed > 1.0 else None

    @property
    def eval_game_speed(self) -> float | None:
        return self.eval_speed if self.eval_speed > 1.0 else None


class Loop:
    """One loop run. `play(specs)` runs real episodes (the pool; tests inject a stand-in)."""

    def __init__(self, cfg: LoopConfig, play=None, now=time.time, log=print):
        self.cfg = cfg
        self.root = confined(cfg.root, SCRATCH_ROOT)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lan_root = Path(cfg.lan_root)
        self.ledger = Ledger(self.root / "ledger.jsonl")
        self.curve = replay.CsvLog(self.root / "curve.csv", jobs.CURVE_FIELDS)
        self.state_path = self.root / "state.json"
        self.ckpt = self.root / "ckpt"
        self.shards = self.root / "replay"
        self.play = play or self._pool_play
        self.now = now
        self.log = log
        self.t_start = now()
        self.state = self._load_state()

    # -- persistence --

    def _load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"iteration": 0, "incumbent": None, "residual": None, "best_real_s": None}

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_path)

    # -- running real episodes --

    def _pool_play(self, specs: list[jobs.Spec]) -> None:
        job_list = [jobs.episode_job(s, self.root, self.lan_root) for s in specs]
        pcfg = pool.PoolConfig(max_workers=self.cfg.workers)
        stop = self.root / "STOP"
        pool.Pool(job_list, self.ledger, pcfg, stop, log=self.log).run()

    def _finals(self) -> dict[str, dict]:
        return jobs.final_records(self.ledger.records())

    def _traces(self) -> list[dict]:
        """Traces the surrogate's correction is fitted on: pristine episodes only (a fast
        game takes different game seconds for the same action), unless `fit_fast`."""
        out = []
        for rec in self._finals().values():
            if not self.cfg.fit_fast and not (rec.get("meta") or {}).get("pristine", True):
                continue
            res = rec.get("result") or {}
            out.extend(res.get("trace") or [])
        return out

    def seed_external(self, dirs: list[Path], shard_dir: Path) -> int:
        """Adopt finished real episodes played elsewhere (a result.json each, and their replay
        shard `<shard_dir>/<dir name>.npz`) so the loop starts from what was already measured."""
        added = 0
        for d in dirs:
            rid = f"ext-{Path(d).name}"
            res_path = Path(d) / "result.json"
            if rid in self.ledger.done_ids() or not res_path.exists():
                continue
            res = json.loads(res_path.read_text())
            self.ledger.append(
                {
                    "id": rid,
                    "status": "ok" if res.get("ok") else "failed",
                    "result": res,
                    "meta": {"stage": "external", "pristine": bool(res.get("pristine"))},
                }
            )
            shard = Path(shard_dir) / f"{Path(d).name}.npz"
            if shard.exists():
                self.shards.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(shard, self.shards / f"ext-{shard.name}")
            added += 1
        return added

    def _stopped(self) -> bool:
        return (self.root / "STOP").exists()

    def _out_of_time(self) -> bool:
        h = self.cfg.stop_after_h
        return bool(h) and (self.now() - self.t_start) / 3600.0 >= h

    def _spec(self, sid: str, agent: str, *, evaluation: bool = False, **kw) -> jobs.Spec:
        c = self.cfg
        speed = c.eval_game_speed if evaluation else c.game_speed
        scale = 1.0 if evaluation or speed is None else c.time_scale
        return jobs.Spec(sid, agent, speed=speed, time_scale=scale, **kw)

    # -- stage 0 --

    def bootstrap(self) -> None:
        if self.state["incumbent"]:
            return
        c = self.cfg
        specs = [
            self._spec(f"boot-ref{i:02d}", "reference", shard=True, tags=(("stage", "bootstrap"),))
            for i in range(c.ref_episodes)
        ]
        self.play(specs)
        residual = self.refit_residual("boot")
        feats, pi, val = learn.bc_samples(residual, c.bc_episodes, c.seed + 1)
        if replay.shards(self.shards):  # the REAL reference samples
            rf, rp, rv = replay.load_window(self.shards)
            reps = max(1, len(feats) // max(1, len(rf)) // 4)
            feats = np.concatenate([feats, *([rf] * reps)])
            pi = np.concatenate([pi, *([rp] * reps)])
            val = np.concatenate([val, *([rv] * reps)])
        cfg = train.TrainConfig(steps=c.bc_steps, seed=c.seed)
        path, metrics = learn.train_net(
            feats,
            pi,
            val,
            self.ckpt,
            "net0",
            cfg=cfg,
            device=c.device,
            width=c.width,
            blocks=c.blocks,
        )
        self.state.update(incumbent=str(path), iteration=0)
        self._save_state()
        self.log(f"[loop] net0 trained on {len(feats)} samples: {metrics}")

    def refit_residual(self, tag: str) -> surrogate.Residual:
        samples = [s for t in [self._traces()] for s in surrogate.samples_from_trace(t)]
        res = learn.fit_residual(samples, seed=self.cfg.seed)
        path = self.ckpt / f"residual-{tag}.json"
        self.ckpt.mkdir(parents=True, exist_ok=True)
        res.save(path)
        self.state["residual"] = str(path)
        self._save_state()
        err = learn.residual_error(res, samples)
        self.log(f"[loop] surrogate correction fitted on {err['n']} real actions: {err}")
        return res

    # -- one iteration --

    def iterate(self, it: int) -> dict:
        c = self.cfg
        inc, residual_path = self.state["incumbent"], self.state["residual"]
        collect = [
            self._spec(
                f"it{it:03d}-col{i:02d}",
                "search",
                net=inc,
                residual=residual_path,
                sims=c.sims,
                noise=True,
                guide_bonus=c.guide_bonus,
                temp_moves=c.temp_moves,
                temp_high=c.temp_high,
                dirichlet_frac=c.dirichlet_frac,
                seed=c.seed * 100000 + it * 100 + i,
                shard=True,
                tags=(("stage", "collect"), ("iteration", str(it))),
            )
            for i in range(c.collect)
        ]
        self.play(collect)
        if self._stopped():  # the pool closed its workers: the collection is incomplete
            return {}
        residual = self.refit_residual(f"it{it:03d}")
        cand_path = self.ckpt / f"it{it:03d}-cand.npz"
        if not cand_path.exists():  # a restart keeps the candidate its evaluation episodes saw
            feats, pi, val = replay.load_window(self.shards)
            cand_path, metrics = learn.train_net(
                feats,
                pi,
                val,
                self.ckpt,
                f"it{it:03d}-cand",
                start=Path(inc),
                cfg=train.TrainConfig(steps=c.steps, seed=c.seed + it),
                device=c.device,
            )
            self.log(f"[loop] candidate trained: {metrics}")
        pairs = jobs.pair_ids(it, c.eval_pairs)
        res_path = self.state["residual"]
        by_id = {}
        for (cid, iid), i in zip(pairs, range(c.eval_pairs), strict=True):
            base = dict(sims=c.sims, noise=False, residual=res_path, seed=i)
            tags = (("stage", "eval"), ("iteration", str(it)), ("pair", str(i)))
            by_id[cid] = self._spec(
                cid,
                "search",
                evaluation=True,
                shard=True,
                net=str(cand_path),
                tags=tags + (("role", "cand"),),
                **base,
            )
            by_id[iid] = self._spec(
                iid,
                "search",
                evaluation=True,
                shard=True,
                net=inc,
                tags=tags + (("role", "inc"),),
                **base,
            )
        self.play([by_id[k] for k in jobs.interleave(pairs)])
        if self._stopped():
            return {}
        outcome = jobs.paired_outcomes(self._finals(), pairs)
        if outcome is None:  # stopped (or killed) before every evaluation episode finished
            self.log(f"[loop] iteration {it}: evaluation incomplete; a restart continues it")
            return {}
        cand_t, inc_t = outcome
        decision = jobs.promotion(cand_t, inc_t, alpha=c.alpha, min_gain_s=c.min_gain_s)
        if decision["promote"]:
            self.state["incumbent"] = str(cand_path)
        self.state["iteration"] = it
        finals = self._finals()
        times = [jobs.outcome_s(r) for r in finals.values()]
        self.state["best_real_s"] = min([t for t in times if t < jobs.FAILED_TIME_S], default=None)
        self._save_state()
        pristine_only = all((r.get("meta") or {}).get("pristine", True) for r in finals.values())
        self.curve.row(
            iteration=it,
            real_episodes=len(finals),
            real_game_hours=round(sum(self._game_seconds(r) for r in finals.values()) / 3600, 2),
            pristine_only=int(pristine_only),
            inc_mean_s=round(float(np.mean(inc_t)), 1),
            cand_mean_s=round(float(np.mean(cand_t)), 1),
            gain_s=round(decision["mean_gain"], 1),
            ci_low=round(decision["ci"][0], 1),
            ci_high=round(decision["ci"][1], 1),
            p_value=round(decision["p_value"], 4),
            dz=round(decision["dz"], 2),
            n_pairs=decision["n"],
            promoted=int(decision["promote"]),
            inc_net=Path(self.state["incumbent"]).name,
            best_real_s=self.state["best_real_s"],
            reached=jobs.reach_rate(cand_t + inc_t),
        )
        self.log(f"[loop] iteration {it}: {decision['method']}; promote={decision['promote']}")
        return {"decision": decision, "residual_samples": residual.n_samples}

    @staticmethod
    def _game_seconds(rec: dict) -> float:
        return float(((rec.get("result") or {}).get("game_s_end")) or 0.0)

    def confirm(self) -> dict | None:
        """The headline check: the final incumbent and the scripted reference plan each play
        `confirm_pairs` PRISTINE real episodes (no RCON, no speed-up), paired side by side;
        written to ``confirm.json`` with the same statistics as a promotion."""
        n = self.cfg.confirm_pairs
        if n <= 0 or not self.state["incumbent"]:
            return None
        pairs = [(f"confirm{i:02d}-inc", f"confirm{i:02d}-ref") for i in range(n)]
        specs = []
        for i, (cid, rid) in enumerate(pairs):
            tags = (("stage", "confirm"), ("pair", str(i)))
            specs.append(
                jobs.Spec(
                    cid,
                    "search",
                    speed=self.cfg.eval_game_speed,
                    net=self.state["incumbent"],
                    residual=self.state["residual"],
                    sims=self.cfg.sims,
                    seed=i,
                    tags=tags + (("role", "inc"),),
                )
            )
            specs.append(
                jobs.Spec(
                    rid,
                    "reference",
                    speed=self.cfg.eval_game_speed,
                    tags=tags + (("role", "ref"),),
                )
            )
        self.play(specs)
        outcome = jobs.paired_outcomes(self._finals(), pairs)
        if outcome is None:
            return None
        inc_t, ref_t = outcome
        decision = jobs.promotion(inc_t, ref_t, alpha=self.cfg.alpha, min_gain_s=0.0)
        out = {"incumbent_s": inc_t, "reference_s": ref_t, "pristine": True, **decision}
        (self.root / "confirm.json").write_text(json.dumps(out, indent=1))
        gain = decision["mean_gain"]
        self.log(f"[loop] pristine confirmation: {decision['method']}; gain {gain:.1f} s")
        return out

    def run(self) -> None:
        self.bootstrap()
        for it in range(self.state["iteration"] + 1, self.cfg.iterations + 1):
            if self._out_of_time() or self._stopped():
                break
            if not self.iterate(it):
                break
        if not self._stopped():
            self.confirm()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    defaults = LoopConfig()
    for name, val in asdict(defaults).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(val), default=val)
    ap.add_argument("--seed-external", nargs="*", default=[], help="finished episode dirs to adopt")
    ap.add_argument("--seed-shards", default="", help="where those episodes' shards are")
    ns = ap.parse_args(argv)
    ext = [Path(d) for d in ns.seed_external]
    shards = ns.seed_shards
    cfg = LoopConfig(
        **{k: v for k, v in vars(ns).items() if k not in ("seed_external", "seed_shards")}
    )
    if not cfg.root or not cfg.lan_root:
        ap.error("--root and --lan-root are required")
    lp = Loop(cfg)
    if ext:
        lp.seed_external([confined(d, SCRATCH_ROOT) for d in ext], confined(shards, SCRATCH_ROOT))
    lp.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
