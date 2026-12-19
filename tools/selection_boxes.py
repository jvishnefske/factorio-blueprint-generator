"""Write live/data/selection-boxes.json from a ``factorio --dump-data`` file.

    python tools/selection_boxes.py <data-raw-dump.json> [out.json]

Maps every entity prototype name to its selection box [x0, y0, x1, y1] (tiles, relative to the
entity position, facing north). The LAN bot points its cursor with it: the game selects the
entity whose selection box is under the pointer, and a tree's box (tall: -2.2 up, 0.6 down)
often covers a building next to it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from factorio_bot.safepath import SCRATCH_ROOT, confined

OUT = Path(__file__).resolve().parent.parent / "live" / "data" / "selection-boxes.json"


def collect(dump: dict) -> dict[str, list[float]]:
    boxes: dict[str, list[float]] = {}
    for protos in dump.values():
        if not isinstance(protos, dict):
            continue
        for name, proto in protos.items():
            box = proto.get("selection_box") if isinstance(proto, dict) else None
            if (
                isinstance(box, list)
                and len(box) == 2
                and all(isinstance(p, list) and len(p) == 2 for p in box)
            ):
                boxes[name] = [box[0][0], box[0][1], box[1][0], box[1][1]]
    return dict(sorted(boxes.items()))


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    src = confined(argv[0], SCRATCH_ROOT)
    out = confined(argv[1], SCRATCH_ROOT) if len(argv) > 1 else OUT
    boxes = collect(json.loads(src.read_text()))
    out.write_text(json.dumps(boxes, separators=(",", ":")) + "\n")
    print(f"{len(boxes)} selection boxes -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
