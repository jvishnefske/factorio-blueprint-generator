"""Own the X11 CLIPBOARD selection on a (private) display and serve a string.

Factorio's ctrl+V reads the CLIPBOARD selection like any X client: the owner
gets a SelectionRequest and answers by writing the text into a property on
the requestor's window. There is no clipboard *store* in X — the owner must
stay alive and keep answering, hence the background thread.

Used for R4 (blueprint-string import without a console): put the blueprint
string on the clipboard of the game's own Xvfb, then ctrl+V into the game
(2.0 imports a blueprint string straight into the cursor) or into the
blueprint library's "import string" box. Vanilla GUI path only; nothing
talks to the game process directly.

The selection *policy* (which conversion targets are offered and what type
each answer carries) lives in `Atoms`/`convert`, which are pure and unit
tested without a display; only `ClipboardOwner` needs X. python-xlib is
imported lazily for the same reason (it comes from the nix shell, not the
repo venv).

Usage (CLI, serves until killed):
    python live/xclip.py :97 --text-file bp.txt
    python live/xclip.py < bp.txt     # display found, text read from stdin
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):  # run as `python live/xclip.py`: make `live.` importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Above this, a requestor would have to be served with the INCR protocol,
# which is not implemented; refusing is better than truncating a blueprint.
MAX_DIRECT_BYTES = 1 << 18


@dataclass(frozen=True)
class Atoms:
    """The interned atom ids this owner needs (plain ints, so testable)."""

    atom: int  # XA_ATOM
    integer: int  # XA_INTEGER
    string: int  # XA_STRING
    targets: int
    timestamp: int
    utf8: int  # UTF8_STRING
    text: int  # TEXT
    plain: int  # text/plain
    plain_utf8: int  # text/plain;charset=utf-8

    def text_targets(self) -> tuple[int, ...]:
        """Conversion targets we answer with the text itself."""
        return (self.utf8, self.text, self.string, self.plain, self.plain_utf8)

    def offered(self) -> list[int]:
        """Answer to a TARGETS request: everything we can convert to."""
        out = [self.targets, self.timestamp]
        for atom in self.text_targets():
            if atom and atom not in out:
                out.append(atom)
        return out


@dataclass(frozen=True)
class Conversion:
    """One selection answer: the property type, its format and its value."""

    type: int
    format: int  # 8 for text, 32 for atom/integer lists
    value: object  # bytes for 8-bit, list[int] for 32-bit


def convert(atoms: Atoms, target: int, data: bytes, own_time: int = 0) -> Conversion | None:
    """Selection-conversion policy. Returns None to refuse the target.

    TEXT is answered as UTF8_STRING (the convention: reply with the type you
    actually used, not with the polymorphic target); XA_STRING and the
    text/plain mime atoms are answered with themselves.
    """
    if target == atoms.targets:
        return Conversion(atoms.atom, 32, atoms.offered())
    if target == atoms.timestamp:
        return Conversion(atoms.integer, 32, [own_time])
    if target in atoms.text_targets():
        if len(data) > MAX_DIRECT_BYTES:
            return None  # would need INCR
        kind = atoms.utf8 if target in (atoms.utf8, atoms.text) else target
        return Conversion(kind, 8, data)
    return None


class ClipboardOwner:
    """Own CLIPBOARD (and PRIMARY) on `display_name` with a fixed text."""

    def __init__(
        self,
        display_name: str,
        text: str,
        selections: tuple[str, ...] = ("CLIPBOARD", "PRIMARY"),
        poll: float = 0.02,
    ):
        from Xlib import X, Xatom
        from Xlib import display as xdisplay
        from Xlib.protocol import event as xevent

        self._X = X
        self._none = X.NONE
        self._notify = xevent.SelectionNotify
        self.poll = poll
        self.data = text.encode()
        self.d = xdisplay.Display(display_name)
        self.atoms = Atoms(
            atom=Xatom.ATOM,
            integer=Xatom.INTEGER,
            string=Xatom.STRING,
            targets=self.d.intern_atom("TARGETS"),
            timestamp=self.d.intern_atom("TIMESTAMP"),
            utf8=self.d.intern_atom("UTF8_STRING"),
            text=self.d.intern_atom("TEXT"),
            plain=self.d.intern_atom("text/plain"),
            plain_utf8=self.d.intern_atom("text/plain;charset=utf-8"),
        )
        self.selections = {name: self.d.intern_atom(name) for name in selections}
        screen = self.d.screen()
        self.win = screen.root.create_window(
            0, 0, 1, 1, 0, screen.root_depth, event_mask=X.PropertyChangeMask
        )
        # Counters, so a live run can prove the game actually fetched the text.
        self.served = 0
        self.refused = 0
        self.errors = 0
        self.lost: list[int] = []
        self.own_time = self._server_time()
        self._own()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    # -- ownership ---------------------------------------------------------

    def _server_time(self, timeout: float = 1.0) -> int:
        """A real server timestamp (zero-length property append -> the
        PropertyNotify carries the server's clock). Needed so a TIMESTAMP
        conversion can report when we took ownership; CurrentTime on fallback."""
        prop = self.d.intern_atom("_FBOT_TIMESTAMP")
        self.win.change_property(prop, self.atoms.string, 8, b"", mode=self._X.PropModeAppend)
        self.d.flush()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            while self.d.pending_events():
                ev = self.d.next_event()
                if ev.type == self._X.PropertyNotify and ev.atom == prop:
                    return ev.time
            time.sleep(0.01)
        return self._X.CurrentTime

    def _own(self) -> None:
        for atom in self.selections.values():
            self.win.set_selection_owner(atom, self.own_time)
        self.d.flush()

    def owns(self, selection: str = "CLIPBOARD") -> bool:
        return self.d.get_selection_owner(self.selections[selection]) == self.win

    def set_text(self, text: str) -> None:
        """Replace the served text (and re-assert ownership if it was lost)."""
        self.data = text.encode()
        self._own()

    # -- request serving ---------------------------------------------------

    def _handle_request(self, ev) -> bool:
        """Answer one SelectionRequest. True if the target was satisfied."""
        prop = ev.property if ev.property else ev.target  # obsolete clients
        conv = convert(self.atoms, ev.target, self.data, self.own_time)
        try:
            if conv is None:
                prop = self._none
                self.refused += 1
            else:
                ev.requestor.change_property(prop, conv.type, conv.format, conv.value)
                self.served += 1
            ev.requestor.send_event(
                self._notify(
                    time=ev.time,
                    requestor=ev.requestor,
                    selection=ev.selection,
                    target=ev.target,
                    property=prop,
                )
            )
        except Exception:
            # A requestor can vanish between request and answer; never let
            # that kill the serving thread.
            self.errors += 1
            return False
        return conv is not None

    def _serve(self) -> None:
        while not self._stop.is_set():
            if not self.d.pending_events():
                self._stop.wait(self.poll)
                continue
            ev = self.d.next_event()
            if ev.type == self._X.SelectionRequest:
                self._handle_request(ev)
                self.d.flush()
            elif ev.type == self._X.SelectionClear:
                self.lost.append(ev.time)

    def stats(self) -> dict[str, int]:
        return {
            "served": self.served,
            "refused": self.refused,
            "errors": self.errors,
            "lost": len(self.lost),
            "bytes": len(self.data),
        }

    # -- teardown ----------------------------------------------------------

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            # Destroying the owning window is how an owner disowns a selection;
            # `set_selection_owner(NONE)` on the window is a BadAtom (NONE is
            # not a selection atom) — it only sets THIS window as owner.
            self.win.destroy()
            self.d.flush()
            self.d.close()
        except Exception:
            pass  # teardown of a dead display connection is best-effort

    def __enter__(self) -> ClipboardOwner:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _text_file(path: str) -> str:
    """The text of a file inside the checkout or the cwd."""
    from factorio_bot.safepath import confined

    return confined(path).read_text()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="own the X CLIPBOARD with a fixed string")
    ap.add_argument(
        "display", nargs="?", help="X display, e.g. :97 (default: the bot's running Xvfb)"
    )
    ap.add_argument("--text", help="text to serve")
    ap.add_argument(
        "--text-file", help="file holding the text to serve ('-' = stdin; default when piped)"
    )
    args = ap.parse_args(argv)
    if not args.text_file and args.text is None and sys.stdin.isatty():
        ap.error("no text: pass --text/--text-file or pipe it on stdin")
    if args.text_file:
        text = sys.stdin.read() if args.text_file == "-" else _text_file(args.text_file)
    elif args.text is not None:
        text = args.text
    else:
        text = sys.stdin.read()
    text = text.rstrip("\n")
    if args.display is None:
        from live.xdisplay import describe, find_display

        try:
            choice = find_display()
        except RuntimeError as e:
            ap.error(str(e))
        else:
            print(describe(choice), flush=True)
            args.display = choice.display
    with ClipboardOwner(args.display, text) as owner:
        print(f"owning CLIPBOARD on {args.display}: {len(owner.data)} bytes", flush=True)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        print(f"stats: {owner.stats()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
