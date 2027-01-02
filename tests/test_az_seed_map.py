"""A macro plan is compiled on the map of the seed it is played on.

The executor compiled every plan on the seed-424242 fixture map, whatever map the sites were
planned on: on other seeds the first ``clear`` step aimed at a tree of the fixture map and
the real game answered "nothing to mine at (58.5, 79.5)" (seed 2688415; five of five other
seeds recorded the same way). "Another seed" here is the fixture map moved a few tiles: the
same ground with every tree, rock and ore tile somewhere else.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from az import executor, guide, macro, sites
from az import world as world_mod
from az.real import episode
from az.real.env import EnvConfig, RealEnv
from az.real.rig import RigConfig
from live.simworld import SimMap
from tests.test_az_real_env import FakeRig

SHIFT = (7, -5)
A = macro.action_id


@pytest.fixture(autouse=True)
def _cwd_is_tmp(tmp_path, monkeypatch):
    """Paths must lie in the cwd, the checkout or the scratch tree (safepath)."""
    monkeypatch.chdir(tmp_path.parent)


def moved(tile):
    return (tile[0] + SHIFT[0], tile[1] + SHIFT[1])


def other_seed_map() -> SimMap:
    base = world_mod.real_map(True)
    return SimMap(
        resources={moved(t): name for t, name in base.resources.items()},
        water={moved(t) for t in base.water},
        trees={moved(t): name for t, name in base.trees.items()},
        rocks={moved(t): name for t, name in base.rocks.items()},
        amounts={moved(t): n for t, n in base.amounts.items()},
    )


@pytest.fixture(scope="module")
def fixture_plan():
    return sites.plan_sites(world_mod.real_map(True))


@pytest.fixture(scope="module")
def other_plan():
    return sites.plan_sites(other_seed_map())


def clears(ex: executor.Executor) -> list:
    return [s for s in ex.comp.steps if s.kind == "mine"]


def test_every_clear_step_aims_at_a_tree_or_rock_of_the_plans_own_map(other_plan):
    terrain = other_seed_map()
    ex = executor.Executor(other_plan)
    res = ex.run(guide.reference_actions())
    assert res.ok, res.error
    aimed = clears(ex)
    assert aimed, "the reference plan clears at least one tree on this ground"
    for step in aimed:
        tile = (math.floor(step.params["x"]), math.floor(step.params["y"]))
        assert terrain.natural(tile), f"{step.describe()} aims at bare ground"


def test_the_other_seed_plays_like_the_fixture_seed_moved(fixture_plan, other_plan):
    here = executor.Executor(fixture_plan)
    there = executor.Executor(other_plan)
    a, b = here.run(guide.reference_actions()), there.run(guide.reference_actions())
    assert a.ok and b.ok
    was = {(s.params["x"], s.params["y"]) for s in clears(here)}
    now = {(s.params["x"], s.params["y"]) for s in clears(there)}
    assert was and was != now  # not one map's trees for both


def test_the_plan_keeps_its_map_as_it_was_before_planning():
    terrain = world_mod.real_map(True)
    plan = sites.plan_sites(terrain)
    fresh = world_mod.real_map(True)
    assert plan.terrain is not terrain
    assert plan.terrain.trees == fresh.trees and plan.terrain.rocks == fresh.rocks
    assert plan.terrain.resources == fresh.resources and plan.terrain.amounts == fresh.amounts


def test_each_executor_uses_up_a_map_of_its_own(fixture_plan):
    trees = dict(fixture_plan.terrain.trees)
    ore = dict(fixture_plan.terrain.amounts)
    ex = executor.Executor(fixture_plan)
    assert ex.run(guide.reference_actions()).ok
    assert clears(ex)
    assert fixture_plan.terrain.trees == trees and fixture_plan.terrain.amounts == ore
    assert ex.comp.terrain is not ex.world.map  # the compiler's and the simulator's differ too


def test_a_plan_that_names_no_map_is_compiled_on_the_fixture_map(fixture_plan):
    bare = replace(fixture_plan, terrain=None)
    ex = executor.Executor(bare)
    ex.run_action(macro.ACTIONS[A("mine", "coal", 5)])
    assert ex.comp.terrain.resources == world_mod.real_map(True).resources


def test_plan_mismatch_names_what_is_not_where_the_plan_wants_it(fixture_plan):
    own = world_mod.real_map(True)
    assert sites.plan_mismatch(fixture_plan, own) is None
    assert "iron-ore drill" in sites.plan_mismatch(fixture_plan, SimMap())
    no_copper = world_mod.real_map(True)
    for tile, name in list(no_copper.resources.items()):
        if name == "copper-ore":
            del no_copper.resources[tile]
    assert "copper-ore drill" in sites.plan_mismatch(fixture_plan, no_copper)
    no_coal = world_mod.real_map(True)
    del no_coal.resources[fixture_plan.mine_tile["coal"]]
    assert "coal to hand-mine" in sites.plan_mismatch(fixture_plan, no_coal)


def test_the_env_refuses_a_plan_made_for_another_map(tmp_path, fixture_plan):
    class OtherSeed(FakeRig):
        def start(self):
            super().start()
            self.terrain = other_seed_map()
            return self

    class SameSeed(FakeRig):
        def start(self):
            super().start()
            self.terrain = world_mod.real_map(True)
            return self

    cfg = EnvConfig(RigConfig(workdir=tmp_path, port=1, oracle_port=2, root=tmp_path))
    env = RealEnv(cfg, fixture_plan, rig_factory=OtherSeed)
    with pytest.raises(RuntimeError, match="another map"):
        env.reset()
    assert env.rig is None and env.backend is None  # the game it started is closed again
    env = RealEnv(cfg, fixture_plan, rig_factory=SameSeed)
    assert not env.reset().done
    env.close()


def test_seed_map_is_the_fixture_for_its_seed_and_the_oracle_read_for_others(tmp_path, monkeypatch):
    from live import lan, oracle

    assert world_mod.seed_map(world_mod.FIXTURE_SEED, None).resources == (
        world_mod.real_map(True).resources
    )
    with pytest.raises(ValueError, match="seed 7"):
        world_mod.seed_map(7, None)
    asked = []

    def oracle_map(root, seed, say):
        asked.append((root, seed))
        return {"resources": [{"name": "coal", "x": 3.5, "y": -2.5, "amount": 9}]}

    monkeypatch.setattr(lan, "oracle_map", oracle_map)
    monkeypatch.setattr(oracle, "PORT", oracle.PORT)
    got = world_mod.seed_map(7, tmp_path, oracle_port=45001)
    assert asked == [(tmp_path, 7)] and oracle.PORT == 45001
    assert got.resources == {(3, -3): "coal"} and got.amounts == {(3, -3): 9}
    world_mod.seed_map(8, tmp_path)
    assert oracle.PORT == 45001  # no port given: the one in use stays


def test_the_episode_cli_plans_the_sites_of_the_seed_it_plays(tmp_path, monkeypatch):
    from live import lan, oracle

    class OtherSeedRig(FakeRig):
        def start(self):
            super().start()
            self.sim.map = other_seed_map()
            self.terrain = other_seed_map()
            return self

    monkeypatch.setattr(lan, "oracle_map", lambda root, seed, say: {"seed": seed})
    monkeypatch.setattr(SimMap, "from_oracle", classmethod(lambda cls, db: other_seed_map()))
    monkeypatch.setattr(oracle, "PORT", oracle.PORT)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps({"actions": [A("mine", "coal", 5)]}))
    base = ["--plan-file", str(plan_file), "--seed", "7"]
    lan_args = ["--root", str(tmp_path), "--port", "1", "--oracle-port", "2"]
    work = tmp_path / "w"
    rc = episode.main(["--workdir", str(work), *base, *lan_args], rig_factory=OtherSeedRig)
    res = json.loads((work / "result.json").read_text())
    assert rc == 1 and res["failure"] is None and res["trace"][0]["ok"]  # one move, no goal
    with pytest.raises(SystemExit):  # no other backend has the map of another seed
        episode.main(["--workdir", str(tmp_path / "h"), *base, "--backend", "headless"])
