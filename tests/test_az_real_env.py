"""az/real/env.py and az/real/episode.py against a stand-in game.

The stand-in is SimWorld wrapped in the readers the real rig offers (az/real/rig.py): it is
used here ONLY to exercise the env's own logic (corrections, mask, done, failures, the plan
agent); no result in docs/AZ-REAL.md comes from it.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from az import guide, macro, sites
from az import world as world_mod
from az.real import episode, obs
from az.real.env import EnvConfig, IllegalAction, RealEnv, RealExecutor
from az.real.rig import RigConfig
from factorio_bot import gamedata
from live.simworld import SimWorld
from live.state import EntityView


class FakeState:
    def __init__(self, sim):
        self.sim = sim

    def read_inventory(self):
        return {k: v for k, v in self.sim.inventory.items() if v}

    def character_position(self):
        return (self.sim.x, self.sim.y)

    def entities_near(self, x, y, radius, contents=False):
        out = []
        for e in self.sim.entities:
            if (e.x - x) ** 2 + (e.y - y) ** 2 <= radius**2:
                have = {k: int(v) for k, v in {**e.inputs, **e.outputs}.items() if int(v)}
                fuel = {k: int(v) for k, v in e.fuel.items() if int(v)}
                out.append(
                    EntityView(0, "x", e.name, e.x, e.y, contents={**have, **fuel}, fuel=fuel)
                )
        return out


class FakeSession:
    def __init__(self, sim):
        self.sim = sim

    @property
    def tick(self):
        return int(self.sim.time * 60)


class FakeResearch:
    def __init__(self, sim, session):
        self.sim, self.session = sim, session

    def __call__(self):
        return (frozenset(self.sim.researched), None)

    @property
    def progress(self):
        return {"ticks": self.session.tick, "progress": 0.0, "queue": []}


class FakeRig:
    def __init__(self, cfg):
        self.cfg = cfg
        self.say = lambda m: None
        self.timings = {"total_s": 0.0}
        self.pristine = True
        self.tick0 = 0
        self.started = False
        self.rcon = None

    def start(self):
        self.sim = SimWorld(
            gd=gamedata.load(),
            sim_map=world_mod.real_map(True),
            inventory=dict(world_mod.START),
            log=lambda m: None,
        )
        self.session = FakeSession(self.sim)
        self.state = FakeState(self.sim)
        self.research = FakeResearch(self.sim, self.session)
        self.backend = self.sim
        self.sleep = self.sim.advance  # waiting in the stand-in is advancing it
        self.started = True
        return self

    def close(self):
        self.started = False

    def audit(self):
        return {"pristine": True, "error": None}


@pytest.fixture(scope="module")
def plan():
    return sites.plan_sites(world_mod.real_map(True))


def make_env(tmp_path, plan):
    cfg = EnvConfig(RigConfig(workdir=tmp_path, port=1, oracle_port=2, root=tmp_path))
    return RealEnv(cfg, plan, rig_factory=FakeRig)


def aid(kind, a="", b=0):
    return macro.action_id(kind, a, b)


def test_reset_gives_the_surrogate_start(tmp_path, plan):
    env = make_env(tmp_path, plan)
    out = env.reset()
    assert out.features.shape == (macro.N_FEATURES,) and not out.done
    ref = macro.MacroGame(plan).features(macro.initial_state())
    assert np.array_equal(out.features, ref)
    assert out.mask[aid("mine", "coal", 20)] and not out.mask[aid("build_power")]
    env.close()


def test_a_start_kit_that_is_not_the_known_one_is_refused(tmp_path, plan):
    class Odd(FakeRig):
        def start(self):
            super().start()
            self.sim.inventory["wood"] = 5
            return self

    cfg = EnvConfig(RigConfig(workdir=tmp_path, port=1, oracle_port=2, root=tmp_path))
    with pytest.raises(RuntimeError, match="start kit"):
        RealEnv(cfg, plan, rig_factory=Odd).reset()


def test_step_runs_primitives_and_returns_real_time(tmp_path, plan):
    env = make_env(tmp_path, plan)
    env.reset()
    out = env.step(aid("mine", "coal", 20))
    assert out.info["ok"] and out.info["dt_real"] > 5 and not out.done
    assert out.reward == pytest.approx(-out.info["dt_real"] / macro.T_SCALE, abs=1e-5)
    assert env.macro.have("coal") == 20.0 and env.macro.t == pytest.approx(out.info["t1"], abs=0.1)
    assert out.info["model_dt"] > 0
    env.close()


def test_illegal_action_is_rejected(tmp_path, plan):
    env = make_env(tmp_path, plan)
    env.reset()
    with pytest.raises(IllegalAction):
        env.step(aid("build_power"))
    env.close()


def test_the_reference_plan_reaches_the_goal(tmp_path, plan):
    env = make_env(tmp_path, plan)
    agent = episode.PlanAgent(guide.reference_actions())
    res = episode.run_episode(env, agent, log=lambda m: None)
    assert res["ok"] and res["goal_reached"] and res["failure"] is None
    assert res["goal_time_s"] == pytest.approx(1394.2, abs=2.0)  # SimWorld's own number
    assert res["moves"] == len(guide.reference_actions()) - agent.skipped
    assert res["recoveries"] == 0 and res["pristine"] is True
    assert len(res["trace"]) == res["moves"] and res["trace"][-1]["goal"]
    json.dumps(res)  # the record is serialisable


def test_features_track_the_surrogate_when_the_game_agrees(tmp_path, plan):
    env = make_env(tmp_path, plan)
    env.reset()
    game = macro.MacroGame(plan)
    ref = macro.initial_state()
    for a in guide.reference_actions()[:14]:
        out = env.step(a)
        ref = game.step(ref, a)[0]
    f_ref = game.features(ref)
    agree = obs.feature_agreement(out.features, f_ref)
    assert agree["mask_agree"]
    assert agree["state_max_abs"] < 0.05
    env.close()


def test_a_failed_primitive_ends_the_episode_with_a_reason(tmp_path, plan, monkeypatch):
    env = make_env(tmp_path, plan)
    env.reset()

    def boom(self, a):
        raise RuntimeError("the protocol dropped")

    monkeypatch.setattr(RealExecutor, "run_action", boom)
    out = env.step(aid("mine", "coal", 5))
    assert out.done and not out.info["ok"] and "protocol dropped" in out.info["failure"]
    assert out.reward < -macro.TRUNCATION_PENALTY / 2
    assert not out.mask.any()
    assert aid("mine", "coal", 5) in env.refused
    env.close()


def test_plan_agent_fills_with_waits_then_skips(plan):
    mask = np.zeros(macro.N_ACTIONS, dtype=bool)
    wait5 = macro.action_id("wait", "", 5)
    mask[wait5] = True
    out = SimpleNamespace(mask=mask, features=np.zeros(macro.N_FEATURES, dtype=np.float32))
    stuck = macro.action_id("build_power")
    agent = episode.PlanAgent([stuck])
    seen = [agent.act(out, None) for _ in range(episode.MAX_FILLER_WAITS)]
    assert seen == [wait5] * episode.MAX_FILLER_WAITS
    assert agent.act(out, None) is None and agent.skipped == 1  # gave up on it, plan exhausted
    mask[stuck] = True
    ok = episode.PlanAgent([stuck])
    assert ok.act(out, None) == stuck and ok.act(out, None) is None
    no_wait = SimpleNamespace(mask=np.zeros(macro.N_ACTIONS, dtype=bool))
    assert episode.PlanAgent([stuck]).act(no_wait, None) is None


def test_legal_mask_never_empty_and_refusals_clear_when_the_world_changes(tmp_path, plan):
    env = make_env(tmp_path, plan)
    env.reset()
    mine = aid("mine", "coal", 5)
    env.refused.add(mine)
    env._refused_key = env._refused_key_now()
    assert not env.legal_mask()[mine]
    env.macro.inv[macro.IDX["coal"]] += 1  # the inventory changed: try again
    assert env.legal_mask()[mine]
    env.game.legal_mask = lambda s: np.zeros(macro.N_ACTIONS, dtype=bool)
    assert env.legal_mask()[aid("wait", "", 5)]
    env.close()


def test_every_step_records_how_far_real_features_are_from_the_surrogate(tmp_path, plan):
    env = make_env(tmp_path, plan)
    env.reset()
    for a in guide.reference_actions()[:10]:
        out = env.step(a)
    ag = out.info["agree"]
    assert set(ag) == {"max_abs", "n_diff", "worst", "mask_diffs"}
    assert ag["max_abs"] < 0.1 and ag["mask_diffs"] == 0
    assert env.trace[-1]["agree"] == ag
    env.model = None  # once the uncorrected rollout would have refused an action it is dropped
    assert "agree" not in env.step(guide.reference_actions()[10]).info
    env.close()
