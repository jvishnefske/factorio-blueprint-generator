"""Tests for the map oracle (live/oracle.py).

Builds a real save with --create (fixed seed, same map-gen the bot uses),
runs dump_map on a copy of it through a headless server, and checks both the
extracted knowledge and the pristine-save guarantees.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "live"))

import oracle  # noqa: E402

MAP_GEN_SETTINGS = {
    "seed": 420000001,
    "starting_area": 2,
    "peaceful_mode": True,
    "autoplace_controls": {"enemy-base": {"frequency": 0, "size": 0}},
}

pytestmark = pytest.mark.game


@pytest.fixture(scope="module")
def create_workdir(tmp_path_factory) -> Path:
    """Build a pristine save via --create in an isolated write-dir."""
    wd = tmp_path_factory.mktemp("create-wd")
    (wd / "config.ini").write_text(f"[path]\nread-data={oracle.FACTORIO_DATA}\nwrite-data={wd}\n")
    (wd / "mgs.json").write_text(json.dumps(MAP_GEN_SETTINGS))
    (wd / "saves").mkdir()
    proc = subprocess.run(
        [
            str(oracle.FACTORIO_BIN),
            "-c",
            str(wd / "config.ini"),
            "--create",
            str(wd / "saves" / "pristine.zip"),
            "--map-gen-settings",
            str(wd / "mgs.json"),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert (wd / "saves" / "pristine.zip").exists()
    return wd


@pytest.fixture(scope="module")
def oracle_run(create_workdir: Path, tmp_path_factory) -> tuple[Path, Path, dict]:
    """Run dump_map once; share (save, oracle workdir, dump) across tests."""
    save = create_workdir / "saves" / "pristine.zip"
    before = save.read_bytes()
    wd = tmp_path_factory.mktemp("oracle-wd")
    dump = oracle.dump_map(save, wd, radius=200)
    assert save.read_bytes() == before, "dump_map modified the original save"
    return save, wd, dump


def test_dump_map_player_and_schema(oracle_run) -> None:
    _, _, dump = oracle_run
    player = dump["player"]
    # Headless --create saves have no connected player; the oracle falls back
    # to the force spawn position and flags the absence of a character.
    assert abs(player["position"]["x"]) < 20
    assert abs(player["position"]["y"]) < 20
    assert isinstance(player["inventory"], dict)
    assert isinstance(player["researched"], list)
    assert isinstance(player["has_character"], bool)
    assert dump["ticks"] >= 0
    # JSON round-trip of the whole dump.
    assert json.loads(json.dumps(dump)) == dump


def test_dump_map_resources(oracle_run) -> None:
    _, _, dump = oracle_run
    resources = dump["resources"]
    assert resources, "no resources found near spawn"
    names = {r["name"] for r in resources}
    for ore in ("iron-ore", "copper-ore", "coal", "stone"):
        assert ore in names, f"{ore} missing near spawn"
    for r in resources:
        # Ore entities sit at tile centers: coordinates are half-integers.
        assert float(2 * r["x"]).is_integer(), r
        assert float(2 * r["y"]).is_integer(), r
        assert isinstance(r["amount"], int) and r["amount"] > 0, r


def test_dump_map_terrain(oracle_run) -> None:
    _, _, dump = oracle_run
    assert dump["water"], "no water tiles found near spawn"
    assert len(dump["water"]) <= 2000
    assert len(dump["trees"]) <= 500
    assert len(dump["rocks"]) <= 200
    for t in dump["water"]:
        assert set(t) == {"x", "y"}


def test_assert_pristine_passes_on_clean_run(create_workdir: Path) -> None:
    oracle.assert_pristine(create_workdir)


def test_assert_pristine_fails_on_oracle_run(oracle_run) -> None:
    _, wd, _ = oracle_run
    with pytest.raises(RuntimeError, match="console command"):
        oracle.assert_pristine(wd)


def test_assert_pristine_rejects_extra_mods(tmp_path: Path) -> None:
    (tmp_path / "mods").mkdir()
    (tmp_path / "mods" / "mod-list.json").write_text(
        json.dumps(
            {
                "mods": [
                    {"name": "base", "enabled": True},
                    {"name": "cheaty-mod", "enabled": True},
                    {"name": "disabled-mod", "enabled": False},
                ]
            }
        )
    )
    with pytest.raises(RuntimeError, match="cheaty-mod"):
        oracle.assert_pristine(tmp_path)
