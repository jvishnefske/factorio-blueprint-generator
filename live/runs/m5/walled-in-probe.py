"""Oracle probe behind tests/data/walled-in-m5-0361-2.0.77.json (run on a COPY of a save).

    python live/runs/m5/walled-in-probe.py <save.zip> <scratch workdir> <out.json>

Lists the entities around m5-0361-walk with their bounding boxes and asks
can_place_entity{name="character"} on a 0.25-tile grid over x 26..48, y 102..122.
The oracle copies the save before touching it; the live game never sees a command.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from live import oracle  # noqa: E402

LUA = r"""
local s = game.surfaces[1]
local out = {ents = {}, grid = {}}
for _, e in pairs(s.find_entities_filtered{area = {{26, 102}, {48, 122}}}) do
  local bb = e.bounding_box
  table.insert(out.ents, {
    name = e.name, type = e.type, x = e.position.x, y = e.position.y,
    l = bb.left_top.x, t = bb.left_top.y, r = bb.right_bottom.x, b = bb.right_bottom.y
  })
end
for j = 0, 79 do
  local row = {}
  for i = 0, 87 do
    local x = 26 + i * 0.25
    local y = 102 + j * 0.25
    row[i + 1] = s.can_place_entity{name = "character", position = {x, y}} and 1 or 0
  end
  out.grid[j + 1] = row
end
helpers.write_file("probe.json", helpers.table_to_json(out))
"""


def main() -> None:
    command = "/c " + " ".join(line.strip() for line in LUA.strip().splitlines()) + "\n"
    result = oracle._run_dump(Path(sys.argv[1]), Path(sys.argv[2]), command, "probe.json")
    Path(sys.argv[3]).write_text(json.dumps(result))
    print("entities:", len(result["ents"]))


if __name__ == "__main__":
    main()
