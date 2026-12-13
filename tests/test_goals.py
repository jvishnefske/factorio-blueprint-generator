"""Milestones as goals, ordered by the game's own requirement graph (live/goals.py)."""

import copy
import inspect
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factorio_bot import gamedata  # noqa: E402
from factorio_bot.gamedata import GameData  # noqa: E402
from live import actions  # noqa: E402
from live import compiler as co  # noqa: E402
from live import goals as gl  # noqa: E402
from live.engine import Engine  # noqa: E402
from live.mission import EntitySpec, Verdict, WorldView  # noqa: E402
from live.simworld import SimMap, SimWorld  # noqa: E402

GD = gamedata.load()
HAND_ORDER = ["M1", "M2", "M3", "M5", "M6", "M7", "M8", "M4", "M9", "M10"]


def graph():
    return gl.graph(GD)


def closure(tech: str) -> set[str]:
    """Prerequisite closure straight from gd.techs (independent of goals.py)."""
    seen, stack = set(), [tech]
    while stack:
        t = stack.pop()
        if t not in seen:
            seen.add(t)
            stack.extend(GD.techs[t].prerequisites)
    return seen


def asserted_techs(goal: gl.Goal) -> set[str]:
    out = set()
    for t in goal.terms:
        if t.kind == "researched":
            out.add(t.args["tech"])
        elif t.kind == "shortcut":
            out.add(GD.shortcuts[t.args["shortcut"]]["technology"])
    return out


# -- the order -------------------------------------------------------------------


def test_every_milestone_is_a_goal_with_a_predicate():
    goals = gl.milestone_goals(GD)
    assert sorted(goals, key=lambda g: int(g[1:])) == [f"M{i}" for i in range(1, 11)]
    for goal in goals.values():
        assert goal.terms and goal.title and goal.description
        assert goal.predicate()


def test_derived_order_is_a_topological_order_of_the_real_tech_graph():
    """If a tech one goal asserts is a prerequisite of a tech another goal needs,
    the first goal comes first - checked against gd.techs directly."""
    order = gl.goal_order(gd=GD)
    goals = gl.milestone_goals(GD)
    need = {
        name: set().union(*(closure(t) for t in asserted_techs(g))) if asserted_techs(g) else set()
        for name, g in goals.items()
    }
    checked = 0
    for a, ga in goals.items():
        for b in goals:
            if a == b:
                continue
            for t in asserted_techs(ga) - asserted_techs(goals[b]):
                if t in need[b]:
                    assert order.index(a) < order.index(b), (a, b, t)
                    checked += 1
    assert checked >= 5  # M3 automation and M7 oil-processing feed M4 and M9 at least


def test_no_goal_precedes_a_prerequisite():
    g = graph()
    order = g.order
    assert sorted(order) == sorted(g.goals)
    for src, dst in g.edges():
        assert order.index(src) < order.index(dst), (src, dst)


def test_the_compiler_takes_its_order_from_the_goal_graph(monkeypatch):
    """The old hand-written list ignored goals.py; now the compiler follows it."""
    monkeypatch.setattr(co, "goal_order", lambda gd=None: ["M2", "M1", "M3"])
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M1")
    assert mission.meta["milestones"] == ["M2", "M1"]


def test_compiler_and_speedrun_use_the_derived_order():
    from live import speedrun

    assert list(speedrun.MILESTONE_ORDER) == gl.goal_order(gd=GD)
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M3")
    assert mission.meta["milestones"] == gl.goal_order("M3", gd=GD)
    with pytest.raises(co.CompileError):
        co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through="M11")


def test_derived_order_and_the_old_hand_order():
    """Same sequence; what differs is which adjacencies are real (see ROADMAP 6)."""
    assert gl.goal_order(gd=GD) == HAND_ORDER
    g = graph()
    # The chain the hand order implied, checked edge by edge.
    reduced = set(g.reduced_edges())
    assert {("M1", "M2"), ("M2", "M3"), ("M3", "M5"), ("M5", "M6")} <= reduced
    assert {("M6", "M7"), ("M7", "M8"), ("M8", "M9"), ("M9", "M10")} <= reduced
    # Not real: M4 before M9 / M10 - neither needs construction robotics.
    assert "M4" not in g.ancestors("M9") | g.ancestors("M10")
    # Nothing needs M4 at all: it is a leaf hanging off M8.
    assert all(src != "M4" for src, _ in g.edges())


def test_goal_order_through_is_a_prefix():
    assert gl.goal_order("M3", gd=GD) == ["M1", "M2", "M3"]
    assert gl.goal_order("M4", gd=GD)[-2:] == ["M8", "M4"]
    with pytest.raises(gl.GoalError):
        gl.goal_order("M0", gd=GD)


# -- M4 after M8, derived -------------------------------------------------------------


def test_m4_lands_after_m8_because_blueprint_import_needs_construction_robotics():
    g = graph()
    assert "M8" in g.prerequisites["M4"]
    r = g.best_reason("M8", "M4")
    text = r.text()
    assert "import-string" in text and "construction-robotics" in text
    assert "chemical-science-pack" in text
    assert "tech:construction-robotics" in r.cites()
    # ...and the gate is game data, not an assertion in goals.py
    assert GD.shortcuts["import-string"]["technology"] == "construction-robotics"


def _mutated(edit) -> GameData:
    raw = copy.deepcopy(GD.raw)
    edit(raw)
    return GameData(raw)


def test_m4_moves_when_the_game_data_changes():
    """Make construction robotics a red-science tech: M4 no longer needs M8."""

    def cheap_bots(raw):
        tech = raw["techs"]["construction-robotics"]
        tech["prerequisites"] = ["automation-science-pack"]
        tech["packs"] = ["automation-science-pack"]
        tech["unit_ingredients"] = [["automation-science-pack", 1]]
        for name in ("roboport", "construction-robot"):
            rec = raw["recipes"][name]
            rec["ingredients"] = [{"name": "iron-plate", "amount": 1, "type": "item"}]

    gd = _mutated(cheap_bots)
    g = gl.build_graph(gd)
    assert "M8" not in g.prerequisites["M4"]
    assert g.order.index("M4") < g.order.index("M8")


# -- explain ------------------------------------------------------------------------


def test_explain_cites_a_real_tech_or_recipe_for_every_edge():
    g = graph()
    assert g.edges()
    for src, dst in g.edges():
        for r in g.reasons[(src, dst)]:
            cites = r.cites()
            assert cites, (src, dst, r.text())
            for c in cites:
                kind, name = c.split(":", 1)
                table = GD.techs if kind == "tech" else GD.recipes
                assert name in table, (src, dst, c)
    for name in g.goals:
        lines = gl.explain(name, gd=GD)
        edges = [x for x in lines if not x.startswith("(not an edge)")]
        assert len(edges) == len(g.prerequisites[name])
        for src in g.prerequisites[name]:
            assert any(x.startswith(f"{src} -> {name} [") for x in edges)
    with pytest.raises(gl.GoalError):
        gl.explain("M42", gd=GD)


def test_the_bootstrap_is_reported_not_kept():
    """M3's red packs: M5 automates them, but M5 needs M3's `automation`."""
    g = graph()
    assert ("M5", "M3") in g.skipped
    assert "M5" not in g.prerequisites["M3"]
    line = next(x for x in gl.explain("M3", gd=GD) if x.startswith("(not an edge) M5"))
    assert "hand-craftable" in line and "automation-science-pack" in line


def test_edges_carry_their_strength():
    g = graph()
    assert g.best_reason("M3", "M5").kind == "implied"  # assembler <- automation
    assert g.best_reason("M7", "M8").kind == "implied"  # sulfur at rate
    assert g.best_reason("M5", "M6").kind == "supply"  # green research eats red packs
    assert g.best_reason("M2", "M3").kind == "delivery"  # steam-power: craft 50 plates
    assert "steam-power" in g.best_reason("M2", "M3").text()
    assert g.strength("M9", "M10") == gl.IMPLIED


def test_rocket_silo_needs_no_purple_or_yellow_science():
    """The old M9 text asked for purple and yellow science; the data does not."""
    needs = gl.Requirements(GD).needs(gl.milestone_goals(GD)["M9"].terms)
    assert ("item", "chemical-science-pack") in needs
    assert ("item", "production-science-pack") not in needs
    assert ("item", "utility-science-pack") not in needs


def test_render_prints_the_dag(capsys, monkeypatch):
    text = gl.render(GD)
    for src, dst in graph().edges():
        assert f"{src} -> {dst} [" in text
    assert "Tie-break" in text and "Transitive reduction" in text
    monkeypatch.delitem(sys.modules, "live.goals")  # run it as `python -m live.goals` does
    runpy.run_module("live.goals", run_name="__main__")
    assert "derived order" in capsys.readouterr().out


# -- cycles and the tie-break ---------------------------------------------------------


def _goal(name, *terms):
    return gl.Goal(name, name, name, tuple(terms))


def test_a_cycle_of_implied_requirements_is_an_error():
    # A asserts automation but needs logistic-science-pack (oil-processing's
    # chain); B asserts logistic-science-pack but needs automation (automation-2).
    goals = {
        "M1": _goal("M1", gl.researched("automation"), gl.researched("oil-processing")),
        "M2": _goal("M2", gl.researched("logistic-science-pack"), gl.researched("automation-2")),
    }
    with pytest.raises(gl.CycleError) as err:
        gl.build_graph(GD, goals)
    assert err.value.cycle[0] == err.value.cycle[-1]
    assert set(err.value.cycle) == {"M1", "M2"}
    assert err.value.reasons


def test_tie_break_is_the_lowest_milestone_number():
    goals = {
        "M3": _goal("M3", gl.researched("logistics")),
        "M1": _goal("M1", gl.stocked("wood", 1)),
        "M2": _goal("M2", gl.researched("steam-power")),
    }
    g = gl.build_graph(GD, goals)
    assert g.order == ["M1", "M2", "M3"]


def test_tie_break_applies_to_goals_freed_by_an_edge():
    """M2 becomes ready only after M1; it still goes before the waiting M3."""
    goals = {"M1": None, "M2": None, "M3": None}
    assert gl._toposort(goals, {("M1", "M2"): []}) == ["M1", "M2", "M3"]
    # the insertion order of the edges does not matter
    edges = {("M8", "M9"): [], ("M8", "M4"): [], ("M7", "M8"): []}
    rev = dict(reversed(list(edges.items())))
    four = {"M4": None, "M7": None, "M8": None, "M9": None}
    assert gl._toposort(four, edges) == gl._toposort(four, rev) == ["M7", "M8", "M4", "M9"]


def test_toposort_reports_a_cycle_it_is_handed():
    with pytest.raises(gl.CycleError):
        gl._toposort({"M1": None, "M2": None}, {("M1", "M2"): [], ("M2", "M1"): []})


# -- the requirement expansion ----------------------------------------------------------


def test_requirements_choose_the_game_route():
    req = gl.Requirements(GD)
    assert req.recipe_for("petroleum-gas").name == "basic-oil-processing"  # not a barrel
    assert req.recipe_for("iron-plate").name == "iron-plate"  # not Vulcanus casting
    assert req.recipe_for("iron-ore") is None
    assert req.extractor_for("crude-oil") == "pumpjack"
    assert req.extractor_for("water") == "offshore-pump"
    assert req.extractor_for("iron-ore") is None  # by hand
    assert req.extractor_for("iron-ore", sustained=True) == "burner-mining-drill"
    assert req.machine_for("chemistry") == "chemical-plant"
    assert req.machine_for("crafting") is None  # the character
    assert req.unlock_tech("iron-plate") is None
    assert req.unlock_tech("plastic-bar") == "plastics"
    assert req.family("labs") == ["biolab", "lab"]
    assert "stone-furnace" in req.family("furnaces")
    assert req.cheapest_entity(req.family("generators")) == "steam-engine"
    with pytest.raises(gl.GoalError):
        req.family("spaceships")


def test_research_needs_a_lab_and_electric_machines_need_power():
    req = gl.Requirements(GD)
    kids = {f for f, _, _ in req.children(("tech", "automation"), 0)}
    assert ("entity", "lab") in kids
    kids = {f for f, _, _ in req.children(("entity", "assembling-machine-1"), 1)}
    assert ("entity", "steam-engine") in kids
    kids = {f for f, _, _ in req.children(("entity", "burner-mining-drill"), 1)}
    assert ("entity", "steam-engine") not in kids
    # so M3's power and lab clauses carry edges of their own
    g = graph()
    facts = {r.fact for r in g.reasons[("M3", "M6")]}
    assert {("entity", "lab"), ("entity", "steam-engine")} <= facts


def test_oil_processing_trigger_needs_a_pumpjack():
    req = gl.Requirements(GD)
    kids = req.children(("tech", "oil-processing"), 0)
    assert any(f == ("entity", "pumpjack") for f, _, _ in kids)


def test_bad_goal_terms_are_rejected():
    req = gl.Requirements(GD)
    with pytest.raises(gl.GoalError):
        gl.built()
    with pytest.raises(gl.GoalError):
        gl.built(entity="lab", family="labs")
    with pytest.raises(gl.GoalError):
        req.needs((gl.researched("warp-drive"),))
    with pytest.raises(gl.GoalError):
        req.needs((gl.stocked("unobtainium", 1),))
    with pytest.raises(gl.GoalError):
        req.needs((gl.built(entity="death-star"),))
    with pytest.raises(gl.GoalError):
        req.needs((gl.built(recipe="no-such-recipe"),))
    with pytest.raises(gl.GoalError):
        req.shortcut_tech("toggle-alt-mode")  # exists, but no tech gates it
    with pytest.raises(gl.GoalError):
        req.term_roots(gl.Term("teleport"))
    with pytest.raises(gl.GoalError):
        gl.Term("teleport").describe()
    with pytest.raises(gl.GoalError):
        gl.evaluate_term(gl.Term("teleport"), WorldView(), gd=GD)


def test_m7_rates_come_from_the_blue_science_recipe_tree():
    m7 = gl.milestone_goals(GD, rates={"chemical-science-pack": 0.2})["M7"]
    rates = {t.args["item"]: t.args["per_s"] for t in m7.terms if t.kind == "rate"}
    # a pack is 3/2 advanced circuits (2 plastic each) and 1/2 sulfur
    assert rates == pytest.approx({"plastic-bar": 0.6, "sulfur": 0.1})


# -- predicates read only what the sensors read ------------------------------------------


def test_every_predicate_reads_only_sensor_state():
    for goal in gl.milestone_goals(GD).values():
        assert goal.reads <= gl.SENSOR_FIELDS, (goal.name, goal.reads - gl.SENSOR_FIELDS)
    assert "entities.status" not in gl.SENSOR_FIELDS  # computed by the game, never stored


def test_sensor_fields_are_what_both_backends_populate():
    """Every field a predicate may read is filled by the simulator and by the
    live backend's observe() (memory reader + autosave oracle)."""
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like())
    view = world.observe()
    live_src = inspect.getsource(actions.LiveBackend.observe)
    for field in gl.SENSOR_FIELDS:
        top, _, sub = field.partition(".")
        assert getattr(view, top) is not None, field
        assert f"{top}=" in live_src, field
        if sub:
            assert f"{sub}=e.{sub}" in live_src, field
            assert sub in EntitySpec.__dataclass_fields__


def _sim(through: str):
    mission = co.compile_mission(terrain=SimMap.nauvis_like(), gd=GD, through=through)
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like())
    engine = Engine(world, log=lambda *_: None, clock=lambda: world.time, sleep=world.advance)
    report = engine.run(mission)
    assert report.ok, report.summary()
    return world


@pytest.mark.parametrize("name", ["M1", "M2", "M3"])
def test_goal_predicate_holds_when_the_simulator_reaches_it(name):
    world = _sim(name)
    check = gl.evaluate(gl.milestone_goals(GD)[name], world.observe(), gd=GD)
    assert check.verdict == Verdict.PASS, check.detail


def test_goal_predicate_is_false_before_the_goal():
    world = SimWorld(gd=GD, sim_map=SimMap.nauvis_like())
    for goal in gl.milestone_goals(GD).values():
        assert gl.evaluate(goal, world.observe(), gd=GD).verdict != Verdict.PASS, goal.name


@pytest.mark.slow
def test_m5_goal_holds_over_a_ten_minute_window_in_the_simulator():
    world = _sim("M5")
    goal = gl.milestone_goals(GD)["M5"]
    before = world.observe()
    world.advance(600)
    after = world.observe()
    check = gl.evaluate(goal, after, before, gd=GD)
    assert check.verdict == Verdict.PASS, check.detail
    assert gl.evaluate(gl.milestone_goals(GD)["M3"], after, gd=GD).verdict == Verdict.PASS


# -- evaluating each kind of clause ------------------------------------------------------


def _view(**kw) -> WorldView:
    return WorldView(**kw)


def test_rate_needs_both_ends_of_a_full_window():
    term = gl.rate("automation-science-pack", 0.3, window=600)
    a = _view(tick=0, production={"automation-science-pack": 0})
    b = _view(tick=600 * 60, production={"automation-science-pack": 160})
    short = _view(tick=60, production={"automation-science-pack": 160})
    slow = _view(tick=600 * 60, production={"automation-science-pack": 100})
    assert gl.evaluate_term(term, b, a, gd=GD).verdict == Verdict.PASS
    assert gl.evaluate_term(term, slow, a, gd=GD).verdict == Verdict.FAIL
    assert gl.evaluate_term(term, short, a, gd=GD).verdict == Verdict.UNKNOWN
    assert gl.evaluate_term(term, b, None, gd=GD).verdict == Verdict.UNKNOWN
    assert gl.evaluate_term(term, b, _view(production={}), gd=GD).verdict == Verdict.UNKNOWN


def test_research_and_launch_are_unknown_when_unobservable():
    assert gl.evaluate_term(gl.researched("automation"), _view(), gd=GD).verdict == Verdict.UNKNOWN
    assert gl.evaluate_term(gl.launched(1), _view(), gd=GD).verdict == Verdict.UNKNOWN
    assert gl.evaluate_term(gl.launched(1), _view(rockets_launched=1), gd=GD)
    sc = gl.shortcut("import-string")
    assert gl.evaluate_term(sc, _view(researched=frozenset({"construction-robotics"})), gd=GD)
    assert not gl.evaluate_term(sc, _view(researched=frozenset()), gd=GD)


def test_stock_counts_inventory_and_chests():
    chest = EntitySpec("wooden-chest", 0, 0, contents={"iron-plate": 60})
    view = _view(inventory={"iron-plate": 40}, entities=[chest])
    assert gl.evaluate_term(gl.stocked("iron-plate", 100), view, gd=GD)
    assert not gl.evaluate_term(gl.stocked("iron-plate", 101), view, gd=GD)


def test_bom_accepts_the_item_or_all_its_parts():
    term = gl.bom("rocket-silo")
    placed = _view(entities=[EntitySpec("rocket-silo", 0, 0)])
    assert gl.evaluate_term(term, placed, gd=GD)  # built counts as on hand
    parts = {i.name: int(i.amount) for i in GD.recipes["rocket-silo"].ingredients}
    assert gl.evaluate_term(term, _view(inventory={"rocket-silo": 1}), gd=GD)
    assert gl.evaluate_term(term, _view(inventory=parts), gd=GD)
    parts["concrete"] -= 1
    check = gl.evaluate_term(term, _view(inventory=parts), gd=GD)
    assert check.verdict == Verdict.FAIL and "concrete" in check.detail


def test_built_by_entity_family_and_recipe():
    ents = [
        EntitySpec("assembling-machine-1", 0, 0, recipe="automation-science-pack"),
        EntitySpec("lab", 5, 5),
    ]
    view = _view(entities=ents)
    assert gl.evaluate_term(gl.built(recipe="automation-science-pack"), view, gd=GD)
    assert not gl.evaluate_term(gl.built(recipe="logistic-science-pack"), view, gd=GD)
    assert gl.evaluate_term(gl.built(family="labs"), view, gd=GD)
    assert not gl.evaluate_term(gl.built(entity="roboport"), view, gd=GD)
    assert not gl.evaluate_term(gl.built(family="labs", count=2), view, gd=GD)


def test_blueprint_needs_the_stamp_to_compare_against():
    term = gl.blueprint_built(entities=2)
    stamp = [("stone-furnace", 1.0, 1.0), ("stone-furnace", 3.0, 1.0)]
    one = _view(entities=[EntitySpec("stone-furnace", 1.0, 1.0)])
    two = _view(entities=[EntitySpec("stone-furnace", x, 1.0) for x in (1.0, 3.0)])
    assert gl.evaluate_term(term, two, gd=GD).verdict == Verdict.UNKNOWN
    assert gl.evaluate_term(term, two, gd=GD, blueprint=stamp)
    assert not gl.evaluate_term(term, one, gd=GD, blueprint=stamp)


def test_evaluate_combines_clauses():
    goal = _goal("M1", gl.stocked("wood", 1), gl.researched("automation"))
    assert gl.evaluate(goal, _view(inventory={"wood": 1}), gd=GD).verdict == Verdict.UNKNOWN
    assert gl.evaluate(goal, _view(), gd=GD).verdict == Verdict.FAIL
    done = _view(inventory={"wood": 1}, researched=frozenset({"automation"}))
    assert gl.evaluate(goal, done, gd=GD).verdict == Verdict.PASS


def test_term_descriptions_say_what_not_how():
    words = ("burner", "hand-fed", "by hand", "feeding")
    for goal in gl.milestone_goals(GD).values():
        text = (goal.title + goal.description + goal.predicate()).lower()
        assert not any(w in text for w in words), (goal.name, text)
    assert "x2" in gl.built(entity="lab", count=2).describe()
