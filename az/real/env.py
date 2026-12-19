"""The real environment: macro actions played on a real headless server.

``reset`` boots a fresh seed-424242 server and the LAN bot; ``step(action)`` runs the macro
action's verified compiler primitives (az/executor.py with az/real/world.RealWorld instead
of SimWorld) through the NetBackend and returns the REAL next state: features of the
surrogate state corrected by what the server's memory shows (az/real/obs.py), the real
elapsed game seconds, what the server allowed (legality), and the failure reason if a
primitive did not verify.

Legality. The mask comes from the corrected state: item counts, machine buffers and
positions are the server's, so "do I hold 10 coal" is answered by the real inventory.
Research is the only part with lag (autosave reads, README of az/real/world.py). What the
mask still gets wrong shows up as a failed step; the env remembers it in ``refused`` (the
try-observe-mask-learn fallback): a refused action stays masked until the inventory or the
researched set changes, and every refusal is in the episode record.

Game-touching, so exercised by the ``-m game`` tests and the real runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from az import macro, sites
from az import world as world_mod
from az.executor import Executor, ReplayError
from az.real import obs as ob
from az.real.rig import GameRig, RigConfig
from az.real.surrogate import CorrectedGame
from az.real.world import RealWorld
from live.engine import VERIFIED, Engine

PACK = "automation-science-pack"


class IllegalAction(ValueError):
    """The caller chose an action the mask forbids."""


class RealExecutor(Executor):
    """The executor, keeping every step result (attempts count the engine's recoveries)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.results: list = []

    def flush(self) -> int:
        new = self.comp.steps[self.cursor :]
        self.cursor = len(self.comp.steps)
        for step in new:
            res = self.engine.run_step(step)
            self.results.append(res)
            if res.status != VERIFIED:
                raise ReplayError(f"{step.describe()}: {res.status} ({res.detail})")
        return len(new)


@dataclass
class StepOut:
    """What ``reset``/``step`` return."""

    features: np.ndarray
    mask: np.ndarray
    reward: float = 0.0
    done: bool = False
    info: dict = field(default_factory=dict)


@dataclass
class EnvConfig:
    rig: RigConfig
    max_moves: int = macro.MAX_MOVES
    max_game_s: float = macro.MAX_TIME


class RealEnv:
    def __init__(self, cfg: EnvConfig, plan: sites.SitePlan | None = None, rig_factory=GameRig):
        self.cfg = cfg
        self.plan = plan or sites.plan_sites(world_mod.real_map(True))
        self.game = CorrectedGame(self.plan)  # the mask knows what real play taught
        self.rig_factory = rig_factory
        self.rig: GameRig | None = None
        self.ex: RealExecutor | None = None
        self.world: RealWorld | None = None
        self.macro: macro.MacroState | None = None
        self.model: macro.MacroState | None = None  # the uncorrected surrogate, for comparison
        self.refused: set[int] = set()
        self._refused_key: tuple | None = None
        self.trace: list[dict] = []
        self.recoveries = 0
        self.mask = np.zeros(macro.N_ACTIONS, dtype=bool)

    # -- lifecycle --

    def reset(self) -> StepOut:
        self.close()
        self.rig = self.rig_factory(self.cfg.rig)
        self.rig.start()
        rig = self.rig
        c = macro.consts()
        n_labs = 1.0
        self.world = RealWorld(
            tick=lambda: rig.session.tick or 0,
            inventory=rig.state.read_inventory,
            research=rig.research,
            entities_at=self._plates_at,
            tick0=rig.tick0,
            sleep=getattr(rig, "sleep", time.sleep),
            exact_research=(rig.rcon.researched if rig.rcon is not None else None),
            tech_seconds=lambda tech: c.units[tech] * c.lab_unit_s / n_labs,
        )
        start = rig.state.read_inventory()
        if dict(start) != dict(world_mod.START):
            raise RuntimeError(f"the start kit is {start}, not {world_mod.START}")
        engine = Engine(rig.backend, journal=self.cfg.rig.workdir / "journal.jsonl", log=rig.say)
        self.ex = RealExecutor(self.plan, start, world=self.world, engine=engine)
        self.macro = macro.initial_state(start)
        self.model = self.macro.clone()
        self.refused.clear()
        self.trace.clear()
        self.recoveries = 0
        return self._out(info={"reset": dict(rig.timings), "pristine": rig.pristine})

    def close(self) -> None:
        if self.rig is not None:
            self.rig.close()
            self.rig = None

    # -- reading the world --

    def _plates_at(self, x: float, y: float) -> dict | None:
        ents = self.rig.state.entities_near(x, y, 1.5, contents=True)
        ents = [e for e in ents if e.contents is not None]
        if not ents:
            return None
        e = min(ents, key=lambda e: (e.x - x) ** 2 + (e.y - y) ** 2)
        return dict(e.contents)

    def _read_machine(self, pos, name: str, kind: str | None = None) -> ob.MachineRead | None:
        ents = [
            e
            for e in self.rig.state.entities_near(pos[0], pos[1], 1.5, contents=True)
            if e.name == name
        ]
        if not ents:
            return None
        e = min(ents, key=lambda e: (e.x - pos[0]) ** 2 + (e.y - pos[1]) ** 2)
        have = e.contents or {}
        fuel = (e.fuel or {}).get("coal", 0)
        ore = plates = 0
        for k in (kind,) if kind else macro.KINDS:  # a machine of unknown kind: whichever it holds
            ore += int(have.get(f"{k}-ore", 0))
            plates += int(have.get(macro.PLATE_OF[k], 0))
        return ob.MachineRead(fuel=int(fuel), ore=ore, plates=plates, packs=int(have.get(PACK, 0)))

    def read_obs(self) -> ob.RealObs:
        rig, ex = self.rig, self.ex
        state = rig.state
        pos = state.character_position() or (0.0, 0.0)
        researched = frozenset(self.world.researched)
        progress = getattr(rig.research, "progress", None) or {}
        pairs = []
        for p in ex.pairs:
            drill = self._read_machine(p["drill"], "burner-mining-drill")
            furnace = self._read_machine(p["furnace"], "stone-furnace", p["kind"])
            pairs.append((drill, furnace))
        return ob.RealObs(
            tick=(rig.session.tick or 0) - rig.tick0,
            pos=pos,
            inventory=state.read_inventory(),
            researched=researched,
            queue=tuple(progress.get("queue") or ()),
            pairs=pairs,
            smelters=[
                self._read_machine(s["pos"], "stone-furnace", s["kind"]) for s in ex.smelters
            ],
            labs=[self._read_machine(pos_, "lab") for pos_ in ex.labs],
            boiler=self._read_machine(ex.boiler, "boiler") if ex.boiler else None,
        )

    # -- legality --

    def _refused_key_now(self) -> tuple:
        s = self.macro
        return (tuple(s.inv), s.researched)

    def legal_mask(self) -> np.ndarray:
        mask = self.game.legal_mask(self.macro).copy()
        if self._refused_key != self._refused_key_now():
            self.refused.clear()
            self._refused_key = self._refused_key_now()
        for a in self.refused:
            mask[a] = False
        if not mask.any() and not self.macro.done:
            mask[macro.action_id("wait", "", macro.WAIT_SECONDS[0])] = True
        return mask

    def _out(self, reward: float = 0.0, done: bool = False, info: dict | None = None) -> StepOut:
        self.mask = self.legal_mask() if not done else np.zeros(macro.N_ACTIONS, dtype=bool)
        feats = macro.features(self.macro, self.mask)
        return StepOut(feats, self.mask, reward, done, info or {})

    # -- one macro action --

    def step(self, action: int) -> StepOut:
        if not self.mask[action]:
            raise IllegalAction(macro.ACTIONS[action].label())
        a = macro.ACTIONS[action]
        wall0 = time.monotonic()
        t0 = self.world.time
        pred, pred_r, _pd = self.game.step(self.macro, action)
        model_dt = -pred_r * macro.T_SCALE  # the surrogate's prediction for this action
        if self.model is not None and self.game.legal_mask(self.model)[action]:
            self.model = self.game.step(self.model, action)[0]
        else:  # the uncorrected rollout would have refused this action: it has diverged
            self.model = None
        failure = None
        n_before = len(self.ex.results)
        try:
            self.ex.run_action(a)
        except ReplayError as exc:
            failure = str(exc)
        except Exception as exc:  # a backend/protocol error ends the episode as a failure
            failure = f"{type(exc).__name__}: {exc}"
        results = self.ex.results[n_before:]
        recoveries = sum(max(0, r.attempts - 1) for r in results)
        self.recoveries += recoveries
        t1 = self.world.time
        try:
            observed = self.read_obs()
        except Exception as exc:
            failure = failure or f"read_obs: {type(exc).__name__}: {exc}"
            observed = None
        goal = self.ex.goal_reached and failure is None
        if observed is not None:
            self.macro = ob.correct(pred, observed, self.plan)
        else:
            self.macro = pred
        self.macro.moves = pred.moves
        done = False
        t_end = t1
        if goal:
            done = True
            t_end = self.ex.goal_time() or t1
            self.macro.done_t = t_end
        elif failure is not None:
            done = True
            self.refused.add(action)
        elif self.macro.moves >= self.cfg.max_moves or t1 >= self.cfg.max_game_s:
            done = True
        dt = t_end - t0
        reward = -dt / macro.T_SCALE
        if done and not goal:
            reward -= macro.TRUNCATION_PENALTY
        rec = {
            "move": self.macro.moves,
            "action": action,
            "label": a.label(),
            "t0": round(t0, 2),
            "t1": round(t_end, 2),
            "dt_real": round(dt, 2),
            "model_dt": round(model_dt, 3),
            "ok": failure is None,
            "failure": failure,
            "recoveries": recoveries,
            "steps": len(results),
            "wall_s": round(time.monotonic() - wall0, 2),
            "goal": goal,
        }
        self.trace.append(rec)
        info = dict(rec)
        if done:
            info["goal_time"] = t_end if goal else None
            info["bracket"] = {k: list(v) for k, v in self.world.research_bracket.items()}
            info["recoveries_total"] = self.recoveries
        out = self._out(reward, done, info)
        if self.model is not None and not done:
            summary = self._agreement(out.features)
            rec["agree"] = info["agree"] = summary
        return out

    def _agreement(self, features: np.ndarray) -> dict:
        """How far the corrected (real) features are from the uncorrected surrogate's own
        rollout of the same actions: the evidence behind docs/AZ-REAL.md's mapping table."""
        base_mask = macro.MacroGame.legal_mask(self.game, self.model)
        ag = ob.feature_agreement(features, macro.features(self.model, base_mask))
        worst = sorted(ag["differs"].items(), key=lambda kv: -kv[1])[:4]
        return {
            "max_abs": round(ag["state_max_abs"], 4),
            "n_diff": len(ag["differs"]),
            "worst": [[int(i), round(float(d), 4)] for i, d in worst],
            "mask_diffs": len(ag["mask_differs"]),
        }
