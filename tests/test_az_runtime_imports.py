"""The rule: the runtime path is numpy-only; torch is for offline training tools."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = [
    "live.azinfer",
    "az.mcts",
    "az.macro",
    "az.sites",
    "az.world",
    "az.guide",
    "az.executor",
    "az.selfplay",
    "az.replay",
    "az.calib",
    "az.real.stats",
    "az.real.ledger",
    "az.real.rcon",
    "az.real.pool",
    "az.real.obs",
    "az.real.world",
    "az.real.surrogate",
    "az.real.jobs",
    "az.real.agent",
    "az.real.env",
    "az.real.episode",
    "az.real.measure",
    "live.engine",
    "live.simworld",
    "live.compiler",
    "live.speedrun",
]
TORCH_ONLY = {
    "az/model.py",
    "az/train.py",
    "az/loop.py",
    "az/bench_infer.py",
    "az/real/learn.py",
    "az/real/loop.py",
}


@pytest.mark.parametrize("module", RUNTIME)
def test_importing_a_runtime_module_never_loads_torch(module):
    code = (
        "import sys, importlib\n"
        f"importlib.import_module({module!r})\n"
        "bad = sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert res.returncode == 0, res.stderr[-600:]


def test_only_the_offline_training_modules_import_torch_at_all():
    offenders = []
    for path in [
        *ROOT.glob("az/*.py"),
        *ROOT.glob("az/real/*.py"),
        *ROOT.glob("live/*.py"),
        *ROOT.glob("factorio_bot/*.py"),
    ]:
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(n == "torch" or n.startswith("torch.") for n in names) and rel not in TORCH_ONLY:
                offenders.append(rel)
    assert not offenders, offenders
