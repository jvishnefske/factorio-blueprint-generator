"""Shared fixtures: one game behind ``live.backend.GameBackend``, whichever game it is.

``fake_backend``  the offline model (``SimGame``): fast suite, no game.
``game_backend``  a real game, parametrized ``headless`` and ``gui`` (both ``-m game``): the
                  same test runs on the console-driven server and on the GUI client.
``any_backend``   all three; tests/test_backend_conformance.py holds each to one contract.

The real games are opened once per test session (a GUI boot takes minutes) and closed at
its end. They are skipped only when the machine cannot run them at all: no Factorio binary,
or for the GUI client no X server / python-xlib. A game that is there and fails is a failure.
"""

from __future__ import annotations

import pytest

#: The real games the shared fixtures open, in the order the tests meet them.
GAME_BACKENDS = ("headless", "gui")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "game: runs a real headless Factorio server (slow; needs the nix store binary)",
    )
    config.addinivalue_line(
        "markers",
        "slow: executes a whole compiled mission in the simulator (minutes, no game)",
    )


def game_unavailable(kind: str) -> str | None:
    """Why this machine cannot run a real `kind` game at all (``None``: it can)."""
    import importlib.util

    from live import oracle

    if not oracle.FACTORIO_BIN.exists():
        return "factorio binary not available"
    if kind == "gui":
        if importlib.util.find_spec("Xlib") is None:
            return "python-xlib not available (the GUI client is driven through XTEST)"
        from live.devshell import tool

        try:
            tool("Xvfb")
        except RuntimeError as exc:
            return f"no X server for the GUI client: {exc}"
    return None


def open_game(kind: str, workdir, **cfg):
    """Open a real `kind` game under `workdir`, or skip when the machine cannot run one."""
    from live.backend import BackendConfig, open_backend

    reason = game_unavailable(kind)
    if reason:
        pytest.skip(reason)
    log = workdir / "backend.log"

    def say(msg) -> None:
        with log.open("a") as fh:
            fh.write(f"{msg}\n")

    if kind == "headless":
        cfg.setdefault("root", (workdir / "root").resolve())
    return open_backend(kind, BackendConfig(workdir=workdir, log=say, **cfg))


@pytest.fixture
def fake_backend(tmp_path):
    """The offline model behind the interface: for tests of callers, never of the game."""
    from live.backend import BackendConfig, open_backend

    game = open_backend("sim", BackendConfig(workdir=tmp_path))
    yield game
    game.close()


@pytest.fixture(scope="session")
def headless_game(tmp_path_factory):
    game = open_game("headless", tmp_path_factory.mktemp("backend-headless").resolve())
    yield game
    game.close()


@pytest.fixture(scope="session")
def gui_game(tmp_path_factory):
    game = open_game("gui", tmp_path_factory.mktemp("backend-gui").resolve())
    yield game
    game.close()


def _game_params():
    return [pytest.param(kind, marks=pytest.mark.game) for kind in GAME_BACKENDS]


@pytest.fixture(params=_game_params())
def game_backend(request):
    """A real game: the headless server, then the GUI client."""
    return request.getfixturevalue(f"{request.param}_game")


@pytest.fixture(params=["sim", *_game_params()])
def any_backend(request):
    """Every backend: the model always, the real games under ``-m game``."""
    if request.param == "sim":
        return request.getfixturevalue("fake_backend")
    return request.getfixturevalue(f"{request.param}_game")
