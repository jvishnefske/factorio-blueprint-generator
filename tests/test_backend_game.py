"""``-m game``: one short self-play episode on each real backend (live/backend.py).

The same env (az/real/env.RealEnv), the same agent and the same record, once on the real
game driven through the Lua console and once on the real GUI client: the first moves of the
reference plan, played closed-loop and read back from the game. The LAN backend has its own
test (tests/test_az_real_game.py), which needs a LAN root.

The headless game lives under this test's own root (``FBOT_HEADLESS_ROOT``), never the
shared one.
"""

from __future__ import annotations

import pytest

from az import guide, macro
from az.real.env import EnvConfig, RealEnv, rig_factory_for
from az.real.episode import PlanAgent, run_episode
from az.real.rig import RigConfig
from tests.conftest import GAME_BACKENDS, game_unavailable

pytestmark = pytest.mark.game

#: Moves of the reference plan the episode plays: hand mining and the first machines.
MOVES = 3


@pytest.mark.parametrize("kind", GAME_BACKENDS)
def test_a_short_self_play_episode_on_the_real_game(kind, tmp_path_factory, monkeypatch):
    reason = game_unavailable(kind)
    if reason:
        pytest.skip(reason)
    work = tmp_path_factory.mktemp(f"selfplay-{kind}").resolve()
    monkeypatch.setenv("FBOT_HEADLESS_ROOT", str(work / "headless-root"))
    lines: list[str] = []

    def log(msg) -> None:
        lines.append(str(msg))
        with (work / "episode.log").open("a") as fh:
            fh.write(f"{msg}\n")

    cfg = EnvConfig(RigConfig(workdir=work, port=0, oracle_port=0, root=work, log=log))
    env = RealEnv(cfg, rig_factory=rig_factory_for(kind))
    actions = guide.reference_actions()[:MOVES]
    result = run_episode(env, PlanAgent(actions), log=log, name=f"selfplay-{kind}")

    assert result["backend"] == kind
    assert result["failure"] is None, result["trace"]
    assert result["moves"] == MOVES and [t["action"] for t in result["trace"]] == actions
    assert all(t["ok"] and t["dt_real"] > 0 for t in result["trace"])
    assert result["game_s_end"] >= sum(t["dt_real"] for t in result["trace"]) - 1.0
    assert result["return"] < 0  # every move cost real game time
    assert not result["goal_reached"]  # three moves are nowhere near the research goal
    # what each game is, as the record must say it
    assert result["pristine"] is (kind == "gui")
    assert result["audit"]["pristine"] is (kind == "gui"), result["audit"]
    assert macro.ACTIONS[actions[0]].label() in "\n".join(lines)
