"""Thin curses front-end for the planner. All logic lives in state.py/render.py."""

from __future__ import annotations

import contextlib

from .. import gamedata
from ..safepath import confined
from .render import render
from .state import Planner

_KEY_TOKENS = {
    10: "ENTER",
    13: "ENTER",
    27: "ESC",
    127: "BACKSPACE",
    8: "BACKSPACE",
}


def key_token(code: int, curses_mod=None) -> str | None:
    """Translate a curses key code into a state-machine token."""
    if curses_mod is not None:
        special = {
            curses_mod.KEY_UP: "UP",
            curses_mod.KEY_DOWN: "DOWN",
            curses_mod.KEY_BACKSPACE: "BACKSPACE",
            curses_mod.KEY_ENTER: "ENTER",
        }
        if code in special:
            return special[code]
    if code in _KEY_TOKENS:
        return _KEY_TOKENS[code]
    if 32 <= code < 127:
        return chr(code)
    return None


def draw(screen, planner: Planner, highlight_attr: int = 0) -> None:
    height, width = screen.getmaxyx()
    lines, highlight = render(planner, width=width - 1)
    screen.erase()
    for y, line in enumerate(lines[: height - 1]):
        attr = highlight_attr if y == highlight else 0
        # curses raises when a write touches the bottom-right cell; harmless.
        with contextlib.suppress(Exception):
            screen.addstr(y, 0, line[: width - 1], attr)
    screen.refresh()


def loop(screen, planner: Planner, curses_mod=None) -> None:
    highlight_attr = curses_mod.A_REVERSE if curses_mod else 0
    while not planner.quit_requested:
        draw(screen, planner, highlight_attr)
        token = key_token(screen.getch(), curses_mod)
        if token is None:
            continue
        if token == "g" and planner.ui_mode == "normal":

            def progress(msg: str) -> None:
                planner.message = msg
                draw(screen, planner, highlight_attr)

            planner.generate(progress=progress)
        else:
            planner.handle(token)


def main(plan_file: str, out_file: str) -> int:
    import curses

    plan_path = confined(plan_file)
    out_path = confined(out_file)
    gd = gamedata.load()
    planner = Planner.load(gd, plan_path, out_path)

    def _run(stdscr):
        curses.curs_set(0)
        loop(stdscr, planner, curses_mod=curses)

    curses.wrapper(_run)
    print(f"plan saved to {plan_file}")
    if planner.out_path.exists():
        print(f"blueprint book: {out_file}")
    return 0
