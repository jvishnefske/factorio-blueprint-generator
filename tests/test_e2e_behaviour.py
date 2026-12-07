"""Ground-truth behavioural tests: blueprints must behave in the real game.

Every test here (marker `game`) runs the FULL pipeline — techstate -> solver
-> layout -> blueprint string — then launches a headless Factorio server,
builds the blueprint from ghosts, feeds its external lanes from infinity
chests/pipes, powers it, and measures the steady-state output rate over the
second half of the run (the first half is warm-up).

Ground truth asserted per case:
- the blueprint builds: every ghost revives (the geometry is valid in-game,
  not merely in our occupancy grid)
- nothing is power-starved (pole coverage is real)
- machines actually reach "working"
- measured items/sec >= RATE_FLOOR * the solver's planned rate

The matrix covers the generator's behavioural surface: single stage, burner
fuel, 3-ingredient long-inserter stages, fluid plumbing, row splitting with
splitter taps, productivity modules, a deep 6-stage chain, and bots mode
(buildability + power only; the scenario has no bot network).

Run with:  .venv/bin/pytest -m game tests/test_e2e_behaviour.py -q
Each case costs roughly 20-80 s wall time; the suite is serial (fixed port).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from factorio_bot import gamedata, layout, solver, techstate  # noqa: E402
from verify import e2e  # noqa: E402
from verify import run as harness  # noqa: E402

pytestmark = pytest.mark.game

RATE_FLOOR = 0.9  # measured steady-state rate must reach 90% of the plan rate


@pytest.fixture(scope="module", autouse=True)
def needs_factorio():
    if not harness.FACTORIO_BIN.exists():
        pytest.skip("factorio binary not available")


def run_case(
    tmp_path,
    target: str,
    rate: float,
    *,
    inputs: tuple[str, ...] = (),
    tech: str = "all",
    modules: str = "none",
    mode: str = "belts",
    ticks: int = 9000,
    timeout: float = 300.0,
    **layout_kw,
):
    """Full pipeline + headless game run; asserts the build-level ground truth."""
    gd = gamedata.load()
    ts = techstate.TechState.from_spec(gd, tech)
    plan = solver.solve(gd, ts, target, rate, inputs=frozenset(inputs), modules=modules)
    bp_string, report = layout.build_blueprint(gd, plan, mode=mode, **layout_kw)
    spec = e2e.build_spec(gd, plan, bp_string, report, ticks=ticks)
    e2e.add_research(spec, ts)
    result = harness.run_verification(spec, workdir=tmp_path / "wd", timeout=timeout)
    assert result["ok"], result
    assert not result["failed_revives"], result
    assert result["power_starved_entities"] == 0, result
    return plan, report, result


def assert_rate(result: dict, rate: float, floor: float = RATE_FLOOR) -> None:
    assert result["machines_working"] >= 1, result
    assert result["rate_per_sec"] >= floor * rate, result


# ---------------------------------------------------------------- belts mode


def test_single_stage_rate(tmp_path):
    """One stage, one belted ingredient: gears from external plates."""
    _, _, result = run_case(
        tmp_path, "iron-gear-wheel", 1.5, inputs=("iron-plate",), tech="packs:red,green"
    )
    assert_rate(result, 1.5)


def test_burner_chain_rate(tmp_path):
    """Stone furnaces burning coal feed an assembler chain (fuel on belt C)."""
    _, _, result = run_case(
        tmp_path, "iron-gear-wheel", 1.0, inputs=("iron-ore",), tech="automation,logistics"
    )
    assert_rate(result, 1.0)


def test_three_ingredient_long_inserters(tmp_path):
    """Belt B + long-handed inserters: 3 belted item ingredients, 4-wide EM plants."""
    _, report, result = run_case(
        tmp_path,
        "advanced-circuit",
        1.0,
        inputs=("electronic-circuit", "plastic-bar", "copper-cable"),
    )
    assert report["counts"].get("long-handed-inserter", 0) >= 1
    assert_rate(result, 1.0)


def test_fluid_stage_rate(tmp_path):
    """External fluid lane -> pipe run -> machine ports (sulfuric acid to batteries)."""
    plan, _, result = run_case(tmp_path, "battery", 1.0, inputs=("iron-plate", "copper-plate"))
    assert "sulfuric-acid" in plan.external_inputs
    assert_rate(result, 1.0)


def test_row_splitting_rate(tmp_path):
    """max_row forces 2 blocks; splitter taps + merged output lane must keep rate."""
    plan, report, result = run_case(
        tmp_path,
        "iron-gear-wheel",
        6.0,
        inputs=("iron-plate",),
        tech="packs:red,green",
        max_row=3,
    )
    assert report["counts"].get(plan.kit.splitter, 0) >= 1  # at least one bus tap splitter
    assert_rate(result, 6.0)


def test_productivity_modules_rate(tmp_path):
    """Module requests get fulfilled and the prod-adjusted plan rate holds."""
    plan, _, result = run_case(
        tmp_path,
        "electronic-circuit",
        2.0,
        inputs=("iron-plate", "copper-plate"),
        modules="prod",
    )
    assert any(st.modules for st in plan.stages)
    assert_rate(result, 2.0)


def test_deep_chain_rate(tmp_path):
    """6-stage chain from ores to processing units; long warm-up, steady state."""
    _, _, result = run_case(tmp_path, "processing-unit", 0.5, ticks=27000, timeout=420.0)
    assert_rate(result, 0.5)


# ----------------------------------------------------------------- bots mode


def test_bots_mode_builds_and_powers(tmp_path):
    """Bots mode ground truth: chests/roboports revive, inserters are powered.

    The scenario has no bot network, so throughput is not measured here —
    this pins down buildability (requester filters import cleanly) and power.
    """
    _, report, result = run_case(
        tmp_path,
        "iron-gear-wheel",
        1.5,
        inputs=("iron-plate",),
        mode="bots",
        ticks=1800,
        roboports=True,
    )
    assert report["io"]["output"]["kind"] == "provider"
    assert result["built"] >= 1
    assert result["rate_per_sec"] == 0  # nothing moves without robots, by design
