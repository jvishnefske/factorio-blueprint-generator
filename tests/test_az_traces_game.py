"""``-m game``: the recorder on a real headless server (ports 38380-38389).

The first macro actions of the scripted plan are played for real under the taps; the trace must
validate, hold a snapshot per step boundary with the real inventory, the per-tick state hash
(when the client supports it) and the character's positions, and the bot must still be
pristine. Needs the game and a LAN root (``FBOT_AZ_LAN_ROOT``: base/, map/, state-offsets.json).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from az import guide, macro
from az.real.env import EnvConfig, RealEnv
from az.real.rig import RigConfig
from az.traces import format as fmt
from az.traces import hook
from az.traces.record import Recorder, host_load

pytestmark = pytest.mark.game

PORT, ORACLE = 38380, 38381


@pytest.fixture(scope="module")
def lan_root():
    root = os.environ.get("FBOT_AZ_LAN_ROOT")
    if not root or not (Path(root) / "base").exists():
        pytest.skip("FBOT_AZ_LAN_ROOT is not set to a LAN root with base/ and map/")
    return Path(root)


def test_recording_a_real_prefix(lan_root, tmp_path_factory):
    work = tmp_path_factory.mktemp("az-traces-game")
    trace_dir = work / "trace"

    def make_recorder(backend):
        header = {
            "trace_id": "game-test",
            "seed": 424242,
            "map_gen": {},
            "game": {},
            "pristine": True,
            "speed": 1.0,
            "plan": {"id": "p", "kind": "scripted", "n_steps": 8},
            "code": {},
            "host": host_load(),
            "recorder": {},
        }
        return Recorder(fmt.TraceWriter(trace_dir, header), hook.readers_for(backend))

    tap = hook.Tap(make_recorder)
    env = RealEnv(
        EnvConfig(RigConfig(workdir=work / "run", port=PORT, oracle_port=ORACLE, root=lan_root))
    )
    try:
        with hook.taps(tap):
            env.reset()
            for a in guide.reference_actions()[:6]:
                out = env.step(a)
                assert out.info["ok"], out.info["failure"]
        audit = env.rig.audit()
    finally:
        env.close()
    tap.finish({"outcome": "prefix"})
    assert audit["pristine"] is True
    assert fmt.validate(trace_dir) == []
    t = fmt.Trace.open(trace_dir)
    assert t.steps and t.snapshots and len(t.snapshots) >= len(t.steps)
    assert any(k["inventory"] for k in t.snapshots[1:])
    assert len(t.ticks["pos_tick"]) > 50
    if tap.crc_supported:
        assert len(t.ticks["crc_tick"]) > 600
    assert t.final["recorder_error_count"] < 5 and macro.N_ACTIONS == 108
