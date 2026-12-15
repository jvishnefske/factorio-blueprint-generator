"""What one instance is in each test mode: the command the orchestrator launches.

Three modes (all driven by a small bot process that is the instance's leader):

- ``headless``: a pristine headless server plus a protocol client that walks and
  mines, both started and closed by `live.scale.bot --mode headless`;
- ``x11``: a GUI Factorio on a private Xvfb with XTEST input, started and closed by
  `live.scale.xbot`;
- ``shared``: ONE headless server (started by the runner, not an instance) and one
  protocol-client bot process per instance (`live.scale.bot --mode client`).

Ports and X displays come from private ranges that exclude the owner's game
(34197), the LAN bot (34297) and the displays in use.
"""

from __future__ import annotations

import socket
import sys
from collections.abc import Callable, Collection
from pathlib import Path

MODES = ("headless", "x11", "shared")
PORT_BASE = 35000
PORT_LAST = 35999
DISPLAY_BASE = 200
FORBIDDEN_PORTS = frozenset({34197, 34297})


def udp_port_free(port: int) -> bool:
    """True if nothing holds the UDP port on any interface."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def pick_port(
    index: int,
    base: int = PORT_BASE,
    last: int = PORT_LAST,
    free: Callable[[int], bool] = udp_port_free,
) -> int:
    """The `index`-th port of the private range that is free now (skipping busy ones)."""
    if not PORT_BASE <= base <= last <= PORT_LAST:
        raise ValueError(f"port range {base}-{last} leaves {PORT_BASE}-{PORT_LAST}")
    for port in range(base + index, last + 1):
        if port not in FORBIDDEN_PORTS and free(port):
            return port
    raise RuntimeError(f"no free UDP port left in {base + index}-{last}")


def pick_display(
    index: int, in_use: Collection[int], base: int = DISPLAY_BASE, limit: int = 1000
) -> str:
    """``:N`` for the `index`-th X display from `base` up that is not in `in_use`."""
    n = base + index
    while n in in_use:
        n += 1
    if n >= base + limit:
        raise RuntimeError("no free X display")
    return f":{n}"


def x_displays_in_use(sock_dir: str = "/tmp/.X11-unix") -> set[int]:
    """Display numbers that have a socket in `sock_dir` (X0 -> 0)."""
    path = Path(sock_dir)
    if not path.is_dir():
        return set()
    return {int(p.name[1:]) for p in path.iterdir() if p.name[1:].isdigit() and p.name[0] == "X"}


def argv_headless(
    name: str, port: int, root: Path, template: Path, ksm: bool, python: str = sys.executable
) -> list[str]:
    cmd = [
        python,
        "-m",
        "live.scale.bot",
        "--mode",
        "headless",
        "--root",
        str(root),
        "--name",
        name,
        "--port",
        str(port),
        "--template",
        str(template),
    ]
    return cmd + (["--ksm"] if ksm else [])


def argv_client(name: str, port: int, python: str = sys.executable) -> list[str]:
    return [
        python,
        "-m",
        "live.scale.bot",
        "--mode",
        "client",
        "--name",
        name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


def argv_x11(
    name: str,
    display: str,
    root: Path,
    save: Path,
    size: str,
    ksm: bool,
    python: str = sys.executable,
) -> list[str]:
    cmd = [
        python,
        "-m",
        "live.scale.xbot",
        "--display",
        display,
        "--root",
        str(root),
        "--name",
        name,
        "--save",
        str(save),
        "--size",
        size,
    ]
    return cmd + (["--ksm"] if ksm else [])
