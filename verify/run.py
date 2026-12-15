"""Run a blueprint through headless Factorio and measure its output rate.

Usage:
    python verify/run.py --spec spec.json [--workdir DIR] [--ticks 9000]
                         [--expect-rate R] [--tolerance 0.1] [--keep]

The JSON spec:
    {
      "bp": "<blueprint string>",
      "ticks": 5400,                # optional, overridable with --ticks
      "inputs": [{"item": "iron-plate", "x": 0, "y": 0, "dir": "S"}, ...],
      "output": {"item": "iron-gear-wheel", "x": 6, "y": 6},
      "research_all": false         # optional
    }

Input/output coordinates are blueprint-local tile coordinates of lane heads
(inputs, belt flowing south) and the output lane tail. The runner assembles a
scenario in <workdir>/scenarios/verify/, launches a headless server, polls
<workdir>/script-output/result.json, kills the server, and reports PASS/FAIL.

Exit codes: 0 pass, 1 fail (rate below expectation or in-game error),
2 timeout or launch failure.
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from factorio_bot import blueprint  # noqa: E402

FACTORIO_BIN = Path(
    "/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/bin/factorio"
)
FACTORIO_DATA = Path(
    "/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/share/factorio/data"
)
SCENARIO_DIR = Path(__file__).resolve().parent / "scenario"
DEFAULT_WORKDIR = Path(__file__).resolve().parent / "workdir"
DEFAULT_TICKS = 9000
DEFAULT_SPEED = 10
PORT = 34999


def lua_literal(value: object, indent: int = 0) -> str:
    """Serialize a Python value (str/bool/num/list/dict) as a Lua literal."""
    pad = "  " * (indent + 1)
    close = "  " * indent
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'
    if isinstance(value, (list, tuple)):
        items = ",\n".join(pad + lua_literal(v, indent + 1) for v in value)
        return "{\n" + items + ",\n" + close + "}" if items else "{}"
    if isinstance(value, dict):
        items = ",\n".join(
            f"{pad}[{lua_literal(str(k))}] = {lua_literal(v, indent + 1)}" for k, v in value.items()
        )
        return "{\n" + items + ",\n" + close + "}" if items else "{}"
    raise TypeError(f"cannot serialize {type(value).__name__} to Lua")


def compute_local_min(bp_string: str) -> dict[str, float]:
    """Min entity-center coordinates in blueprint-local space (per axis)."""
    data = blueprint.decode(bp_string)
    entities = data["blueprint"]["entities"]
    if not entities:
        raise ValueError("blueprint has no entities")
    return {
        "x": min(e["position"]["x"] for e in entities),
        "y": min(e["position"]["y"] for e in entities),
    }


def make_spec_lua(spec: dict, ticks: int, speed: int = DEFAULT_SPEED) -> str:
    """Generate the scenario's spec.lua from a JSON spec dict."""
    table = {
        "bp": spec["bp"],
        "ticks": ticks,
        "speed": speed,
        "local_min": compute_local_min(spec["bp"]),
        "inputs": spec.get("inputs", []),
        "research_all": bool(spec.get("research_all", False)),
        "research": spec.get("research", []),
    }
    # Output is optional: bots-mode blueprints have no belt tail to capture;
    # the run then verifies buildability and power only.
    if spec.get("output") is not None:
        table["output"] = spec["output"]
    return "return " + lua_literal(table) + "\n"


def make_config_ini(workdir: Path) -> str:
    return f"[path]\nread-data={FACTORIO_DATA}\nwrite-data={workdir}\n"


def make_server_settings() -> dict:
    return {
        "name": "verify",
        "description": "factorio-bot blueprint verification",
        "visibility": {"public": False, "lan": False},
        "max_players": 1,
        "auto_pause": False,
        "auto_pause_when_players_connect": False,
        "require_user_verification": False,
        "autosave_interval": 0,
        "autosave_slots": 1,
        "non_blocking_saving": False,
    }


def prepare_workdir(workdir: Path, spec: dict, ticks: int, speed: int) -> None:
    scenario_dst = workdir / "scenarios" / "verify"
    scenario_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(SCENARIO_DIR / "control.lua", scenario_dst / "control.lua")
    (scenario_dst / "spec.lua").write_text(make_spec_lua(spec, ticks, speed))
    (workdir / "config.ini").write_text(make_config_ini(workdir))
    (workdir / "server-settings.json").write_text(json.dumps(make_server_settings(), indent=2))
    # Remove stale results from a previous run.
    for name in ("result.json", "progress.json"):
        stale = workdir / "script-output" / name
        stale.unlink(missing_ok=True)


def run_verification(
    spec: dict,
    workdir: Path = DEFAULT_WORKDIR,
    ticks: int | None = None,
    speed: int = DEFAULT_SPEED,
    timeout: float = 240.0,
    port: int = PORT,
) -> dict:
    """Run the full loop; returns the result dict from result.json.

    Raises TimeoutError if the server never produces a result, RuntimeError if
    it exits early without one.
    """
    ticks = ticks or spec.get("ticks") or DEFAULT_TICKS
    workdir = Path(workdir).resolve()
    prepare_workdir(workdir, spec, ticks, speed)
    result_path = workdir / "script-output" / "result.json"
    stdout_log = workdir / "server-stdout.log"

    cmd = [
        str(FACTORIO_BIN),
        "-c",
        str(workdir / "config.ini"),
        "--start-server-load-scenario",
        "verify",
        "--server-settings",
        str(workdir / "server-settings.json"),
        "--port",
        str(port),
        "--bind",
        "127.0.0.1",
    ]
    with stdout_log.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if result_path.exists():
                time.sleep(0.5)  # let the write finish
                break
            if proc.poll() is not None:
                raise RuntimeError(
                    f"factorio exited early (code {proc.returncode}); "
                    f"see {stdout_log} and {workdir / 'factorio-current.log'}"
                )
            time.sleep(0.5)
        else:
            raise TimeoutError(
                f"no result.json after {timeout}s; see {stdout_log} "
                f"and {workdir / 'factorio-current.log'}"
            )
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    return json.loads(result_path.read_text())


def evaluate(result: dict, expect_rate: float | None, tolerance: float) -> bool:
    if not result.get("ok", False):
        return False
    if expect_rate is None:
        return True
    return result.get("rate_per_sec", 0.0) >= (1.0 - tolerance) * expect_rate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="path to JSON spec file")
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    parser.add_argument("--ticks", type=int, default=None)
    parser.add_argument("--speed", type=int, default=DEFAULT_SPEED)
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--expect-rate", type=float, default=None)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.1,
        help="pass if measured >= (1 - tolerance) * expected (default 0.1)",
    )
    parser.add_argument("--keep", action="store_true", help="retain the workdir after the run")
    args = parser.parse_args(argv)
    from factorio_bot.safepath import confined

    # Both resolved and kept to the checkout or the cwd: the workdir is wiped.
    args.spec = confined(args.spec)
    args.workdir = confined(args.workdir)
    spec = json.loads(args.spec.read_text())
    try:
        result = run_verification(
            spec,
            workdir=args.workdir,
            ticks=args.ticks,
            speed=args.speed,
            timeout=args.timeout,
        )
    except (TimeoutError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2))
    passed = evaluate(result, args.expect_rate, args.tolerance)
    if args.expect_rate is not None:
        print(
            f"measured {result.get('rate_per_sec', 0.0):.3f}/s, "
            f"expected {args.expect_rate:.3f}/s "
            f"(floor {(1 - args.tolerance) * args.expect_rate:.3f}/s)"
        )
    print("PASS" if passed else "FAIL")
    if passed and not args.keep:
        shutil.rmtree(args.workdir, ignore_errors=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
