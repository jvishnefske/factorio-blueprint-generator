"""Full-pipeline test: generate a blueprint and measure its rate in headless Factorio."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from factorio_bot import gamedata, layout, solver, techstate  # noqa: E402
from verify import e2e  # noqa: E402
from verify import run as harness  # noqa: E402


@pytest.mark.game
def test_electronic_circuit_rate(tmp_path):
    gd = gamedata.load()
    tech = techstate.TechState.from_spec(gd, "packs:red,green")
    plan = solver.solve(
        gd,
        tech,
        "electronic-circuit",
        3.0,
        inputs=frozenset({"iron-plate", "copper-plate"}),
    )
    bp_string, report = layout.build_blueprint(gd, plan, mode="belts")

    spec = e2e.build_spec(gd, plan, bp_string, report, ticks=9000)
    e2e.add_research(spec, tech)
    result = harness.run_verification(spec, workdir=tmp_path / "wd", timeout=150.0)

    assert result["ok"], result
    assert not result["failed_revives"]
    assert result["rate_per_sec"] >= 0.9 * 3.0, result
