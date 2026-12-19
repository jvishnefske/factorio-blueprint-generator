"""``-m game``: the real environment on a real headless server (ports 36950-36959).

The first actions of the scripted reference plan are played for real; the corrected state's
features must agree with the surrogate's own rollout of the same actions within the
tolerances of docs/AZ-REAL.md, and the mask must match exactly. Needs the game and the LAN
root of docs/AZ-REAL.md (``FBOT_AZ_LAN_ROOT``: base/, map/, state-offsets.json).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from az import guide, macro
from az.real import obs
from az.real.env import EnvConfig, RealEnv
from az.real.rig import RigConfig

pytestmark = pytest.mark.game

PORT, ORACLE = 36950, 36951


@pytest.fixture(scope="module")
def lan_root():
    root = os.environ.get("FBOT_AZ_LAN_ROOT")
    if not root or not (Path(root) / "base").exists():
        pytest.skip("FBOT_AZ_LAN_ROOT is not set to a LAN root with base/ and map/")
    return Path(root)


def test_reference_prefix_on_the_real_server(lan_root, tmp_path_factory):
    work = tmp_path_factory.mktemp("az-real-game")
    env = RealEnv(EnvConfig(RigConfig(workdir=work, port=PORT, oracle_port=ORACLE, root=lan_root)))
    try:
        env.reset()
        model = macro.initial_state()
        game = macro.MacroGame(env.plan)
        out = None
        for a in guide.reference_actions()[:8]:
            out = env.step(a)
            assert out.info["ok"], out.info["failure"]
            model = game.step(model, a)[0]
        agree = obs.feature_agreement(out.features, game.features(model))
        assert agree["mask_agree"], agree
        # whatever differs must be a feature the real server only approximates
        unexplained = set(agree["differs"]) - set(obs.UNOBSERVABLE) - {0}
        assert all(agree["differs"][i] < 0.1 for i in unexplained), agree
        assert out.info["recoveries"] == 0 or out.info["recoveries"] < 5
        assert env.rig.audit()["pristine"] is True
    finally:
        env.close()
