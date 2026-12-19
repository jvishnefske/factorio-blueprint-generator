-- Race: N players, N separate spawns on one map, every spawn an exact clone of spawn 1.
-- Vanilla rules otherwise (no command, no mod): each player is alone in a force of its own,
-- starts with the freeplay kit, and the first force to finish research GOAL wins.
-- If LIMIT ticks pass first, forces are ranked by progress on GOAL. The result is written
-- once as one `RACE_RESULT {json}` line with log() (server stdout), and into storage.race.
-- N, GOAL, LIMIT are rewritten by live/race.py:render_scenario.
local N = 2 -- @N
local GOAL = "automation" -- @GOAL
local LIMIT = 216000 -- @LIMIT
local SPACING = 1024 -- tiles between spawns (a multiple of 32)
local RADIUS = 160 -- half-size of the cloned square (a multiple of 32)
local KIT = {
  {name = "iron-plate", count = 8}, {name = "wood", count = 1}, {name = "pistol", count = 1},
  {name = "firearm-magazine", count = 10}, {name = "burner-mining-drill", count = 1},
  {name = "stone-furnace", count = 1},
}

local function spawn_pos(i) return {x = (i - 1) * SPACING, y = 0} end

local function resources(surface, i)
  local c = spawn_pos(i)
  local counts = {}
  for _, r in pairs(surface.find_entities_filtered{
      area = {{c.x - RADIUS, c.y - RADIUS}, {c.x + RADIUS, c.y + RADIUS}}, type = "resource"}) do
    counts[r.name] = (counts[r.name] or 0) + r.amount
  end
  return counts
end

local function same(a, b)
  for k, v in pairs(a) do if b[k] ~= v then return false end end
  for k, v in pairs(b) do if a[k] ~= v then return false end end
  return true
end

local function build()
  local s = game.surfaces[1]
  for i = 1, N do
    local c = spawn_pos(i)
    s.request_to_generate_chunks(c, RADIUS / 32 + 1)
  end
  s.force_generate_chunk_requests()
  local src = {{-RADIUS, -RADIUS}, {RADIUS, RADIUS}}
  for i = 2, N do
    local c = spawn_pos(i)
    s.clone_area{
      source_area = src, destination_area = {{c.x - RADIUS, -RADIUS}, {c.x + RADIUS, RADIUS}},
      clone_tiles = true, clone_entities = true, clone_decoratives = true,
      clear_destination_entities = true, clear_destination_decoratives = true, expand_map = false}
  end
  local ok = true
  local base = resources(s, 1)
  for i = 2, N do ok = ok and same(base, resources(s, i)) end
  log("RACE_MIRROR " .. helpers.table_to_json{ok = ok, slots = N, resources = base})
  storage.race = {slots = {}, finish = {}, done = false}
end

local function force_of(i) return "team-" .. i end

local function rank()
  local rows = {}
  for i = 1, N do
    local f = game.forces[force_of(i)]
    local row = {slot = i, force = force_of(i), player = storage.race.slots[i],
                 finish_tick = storage.race.finish[i]}
    if f and not row.finish_tick then
      row.progress = (f.current_research and f.current_research.name == GOAL)
        and f.research_progress or (f.technologies[GOAL].researched and 1 or 0)
    end
    rows[#rows + 1] = row
  end
  table.sort(rows, function(a, b)
    if a.finish_tick and b.finish_tick then return a.finish_tick < b.finish_tick end
    if a.finish_tick then return true end
    if b.finish_tick then return false end
    return (a.progress or 0) > (b.progress or 0)
  end)
  return rows
end

local function conclude(reason)
  local r = storage.race
  if r.done then return end
  r.done = true
  local rows = rank()
  -- a tie (same finish tick, or same progress) is a draw, not a win
  local draw = #rows > 1 and rows[1].finish_tick == rows[2].finish_tick
    and rows[1].progress == rows[2].progress
  r.result = {reason = reason, tick = game.tick, goal = GOAL, ranking = rows,
              winner = (not draw) and rows[1].slot or nil}
  log("RACE_RESULT " .. helpers.table_to_json(r.result))
  game.print("Race over: " .. (draw and "draw" or ("winner " .. rows[1].force)))
end

script.on_init(build)

script.on_event(defines.events.on_player_created, function(e)
  local p = game.get_player(e.player_index)
  local r = storage.race
  local i
  for k = 1, N do if not r.slots[k] then i = k; break end end
  if not i then return end -- more players than spawns: a spectator in the default force
  r.slots[i] = p.name
  local f = game.forces[force_of(i)] or game.create_force(force_of(i))
  local s = game.surfaces[1]
  f.set_spawn_position(spawn_pos(i), s)
  p.force = f
  p.teleport(s.find_non_colliding_position("character", spawn_pos(i), 32, 1) or spawn_pos(i), s)
  for _, it in pairs(KIT) do p.insert(it) end
  log("RACE_SPAWN " .. helpers.table_to_json{slot = i, player = p.name, pos = spawn_pos(i)})
end)

script.on_event(defines.events.on_research_finished, function(e)
  local r = storage.race
  if r.done or e.research.name ~= GOAL then return end
  for i = 1, N do
    if e.research.force.name == force_of(i) and not r.finish[i] then r.finish[i] = game.tick end
  end
  conclude("goal")
end)

script.on_nth_tick(60, function()
  if storage.race and not storage.race.done and game.tick >= LIMIT then conclude("limit") end
end)
