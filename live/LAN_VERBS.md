# Input actions a protocol-only bot needs: ground truth from the real GUI client

Factorio 2.0.77 (Space Age). Everything here comes from one capture of the real GUI client
driven by xdotool, `tests/fixtures/netcap-verbs.fcap` (tool: `tools/netcap_verbs.py`), decoded
with `live/netverbs_decode.py` and pinned by `tests/test_netcap_verbs.py`, and from a live
run of `live/netclient.py` that sent the same actions to a pristine server and read the
effects back from the server's memory (`tools/netbot_verbs_probe.py`).

**Labels.**

- **[CAPTURE]**: the bytes are in `tests/fixtures/netcap-verbs.fcap`. Evidence is given as
  `rec R off O tick T`: R = 0-based datagram index in the fixture, O = byte offset of the
  action's first byte (its opt_u16 type) in that datagram, T = the closure tick. The data
  starts 2 bytes after O (type byte + player-delta byte).
- **[PROBE]**: not in the fixture. Sent with `NetClient.act` by `tools/netbot_verbs_probe.py`
  against our pristine server; the effect was read from server memory (25 of 25 checks green
  in the final run; the server logged no warning about any action).
- **[SEEN]**: observed in a lab run of the GUI client (screenshots / inventory reads), but the
  bytes are not in the fixture.
- **[DECOMP]**: decompile only. **[INFERRED]**: deduced from [CAPTURE] bytes, with the argument
  given.

## 0. Conventions shared by all verbs

**Ids.** Item, recipe and technology ids are `PrototypeList` indices
(`servermem.prototype_ids`). Seen on the wire and matched to names in
`netcap-verbs-events.json` ("prototype-ids"): items wooden-chest 1, burner-mining-drill 93,
stone-furnace 98, wood 133; recipes wooden-chest 1, stone-furnace 103, iron-gear-wheel 218.
Quality id 1 = normal (every stack in the capture). [CAPTURE]

**Item stack location** (`ClientItemStackLocation`, used by the six inventory verbs). This
is exactly what `netproto.py` already calls `item_loc` (its `_read_item_loc` decodes every
capture byte-identically, `tests/test_netcap_verbs.py::test_netproto_codec_round_trips_the_real_bytes`):

| field | type | meaning |
|---|---|---|
| item | u16 | id of what the client sees **in the clicked slot**; 0 = the slot is empty [CAPTURE rec 73] |
| quality | u8 | only if item != 0; 1 = normal |
| (unknown) | u64 | 0 in every capture |
| kind | u8 | 0 = a slot of an inventory (all that was seen) |
| inventory | u8 | only if kind == 0. `defines.inventory`: 1 = character main inventory, 1 = chest, 1 = furnace fuel [CAPTURE rec 84] |
| slot | u16 | only if kind == 0. 0-based, row-major, 10 per row |
| source | u8 | whose inventory: **1 = the player's own, 4 = the entity whose GUI is open** [CAPTURE rec 68 vs 69]. The deserialiser accepts 0,1,2,4,5,6,7,8,11,12,17 [DECOMP `RelativeItemStackLocation(Deserialiser&)` 0x29d4da0] |

The verbs that take it add one more byte (`ItemStackTransferSpecification`: location + u8,
0 in every capture).

**Selection.** Verbs that act on "the entity under the pointer" (OpenGui, BeginMining,
FastEntityTransfer, RotateEntity) use the player's *selected entity*, which the server holds
from the last `SelectedEntityChanged*`. The real client sends one when the pointer moves onto
something and never in the same tick as the verb (section 11). A bot sends
`SelectedEntityChanged(MapPosition)` itself: **[PROBE] every verb below worked that way**.

**Trap: trees.** "The entity at a position" can be a tree: their selection boxes are tall and
overlap the next tiles. In a forest the probe's `SelectedEntityChanged` on a chest picked a
tree, `OpenGui` then opened nothing and every transfer was a silent no-op. Build and select on
open ground (>= 4 tiles from any tree worked). [PROBE]

**No server rejection seen.** Not one of the 119 client actions (29 types) in the fixture or of the
probe's actions produced a `Bad InputAction` / "can't be used by a client" / disconnect line; the only
warnings were the usual "wants a heartbeat we don't have" resend notes. Actions the server
cannot apply (transfer with no GUI open, a build with no item in hand) are silently ignored.

## 1. OpenCharacterGui (6), CloseGui (61), OpenGui (5)

| id | name | data |
|---|---|---|
| 6 | OpenCharacterGui | none (key E, GUI closed) |
| 61 | CloseGui | u8, always 0 (E / click away) |
| 5 | OpenGui | none: opens the selected entity (left click, empty hand) |

- OpenCharacterGui: [CAPTURE] rec 22 off 15 tick 2327. If something was selected the client
  sends `SelectedEntityCleared (10)` in the next tick (rec 60/61, tick 4373/4374).
- CloseGui: 10 of them in the fixture, all data `00`; rec 24 off 15 tick 2432. The tick after,
  the client re-selects whatever is under the pointer (rec 25, `SelectedEntityChangedVeryClose`).
- OpenGui: rec 66 off 15 tick 4715, **with `StopDragBuild (50)` as action #1 of the same
  closure** (off 17): a left click is "press = Build/OpenGui, release = StopDragBuild". The
  client sends `SelectedEntityCleared` in the next tick (the GUI took over).
- [PROBE] `SelectedEntityChanged` + `OpenGui` opened a chest and a furnace; `CloseGui(0)` closed
  them; no `StopDragBuild` needed.

```python
client.act(P.ACTION["OpenCharacterGui"])
client.act(P.ACTION["SelectedEntityChanged"], fx(x), fx(y))   # fx = round(v * 256)
client.act(P.ACTION["OpenGui"])
client.act(P.ACTION["CloseGui"], 0)
```

Unverified: OpenGui on machines with a recipe picker (assembler), a lab, a silo.

## 2. CursorTransfer (76) and CursorSplit (77): click / right-click a slot

Layout: one **item stack location** (section 0). **netproto.py has no layout for them yet**
(proposal in section 13).

| | data |
|---|---|
| CursorTransfer | item_loc |
| CursorSplit | item_loc |

Semantics (left / right click on a slot with the GUI open). The data says *which slot* and what
the client believes is in it; the server works out pick up / put down / swap from its own cursor.

- **Pick up** the whole stack: `CursorTransfer` with the slot's item. rec 23 off 15 tick 2390:
  `62 00 | 01 | 00*8 | 00 | 01 | 01 00 | 01` = item 98 (stone-furnace), quality 1, u64 0,
  kind 0, inventory 1, slot 1, source 1. [CAPTURE]
- **Put down** into an empty slot: `CursorTransfer` with **item 0** and no quality byte.
  rec 73 off 15: `00 00 | 00*8 | 00 | 01 | 00 00 | 04` = empty chest slot 0 of the opened
  entity. [CAPTURE]
- **Take half**: `CursorSplit` on the slot, rec 74 (chest slot, wood) and rec 87 (inventory
  slot, wood). [CAPTURE] [PROBE]: 7 wood -> 4 on the cursor (rounded up).
- A click on an empty slot with an empty hand is still sent (item 0) and ignored. [SEEN] in the
  lab; [PROBE] `CursorTransfer(loc(0, 0))` tolerated.
- Pick, put, split, and the empty-slot put all worked from `NetClient.act`. [PROBE]
- Whether the server checks that `item` matches the slot: not tested (always sent the truth).
- Closing the GUI keeps the stack on the cursor (that is how a building is "in hand"):
  rec 56 -> CloseGui rec 57 -> Build rec 58. `ClearCursor` (section 10) returns it.

```python
def loc(item, slot, source=1, inventory=1):          # source 4 = the opened entity
    return (item, 1 if item else None, 0, 0, (inventory, slot), source)
client.act(P.ACTION["CursorTransfer"], loc(items["stone-furnace"], slot))   # pick up
client.act(P.ACTION["CursorTransfer"], loc(0, free_slot))                   # put down
client.act(P.ACTION["CursorSplit"], loc(items["wood"], slot))               # half
```

## 3. StackTransfer (78), InventoryTransfer (81), StackSplit (89), InventorySplit (90)

Layout: item stack location + u8 (0). **netproto.py's existing `("item_loc", "u8")` is already
right for all four.** Keys: shift+click, ctrl+click, shift+right-click, ctrl+right-click on a
slot of a screen that has two inventories (chest, furnace).

| id | key | seen |
|---|---|---|
| 78 StackTransfer | shift+LMB | rec 68 tick 4816 (own slot 1 -> chest); rec 69 tick 4903 (chest slot 0 -> own) |
| 81 InventoryTransfer | ctrl+LMB | rec 71 tick 4989 |
| 89 StackSplit | shift+RMB | rec 76 tick 5319 (chest slot 0) |
| 90 InventorySplit | ctrl+RMB | rec 77 tick 5406 (own slot 1) |

All [CAPTURE]. The location is the *source* stack; the server picks the destination (the other
inventory of the open screen). rec 68 data
`85 00 01 | 00*8 | 00 | 01 | 01 00 | 01 | 00` = wood, own inventory (source 1) slot 1; rec 69
`... 01 | 00 00 | 04 | 00` = chest slot 0, source 4.

- Into a furnace (`StackTransfer`, rec 83) the whole 11-wood stack went to the fuel slot; out of
  it, source 4, inventory 1 slot 0 (rec 84). [CAPTURE] bytes; the 11 is from the lab screenshot.
- [PROBE] StackTransfer moved the whole stack both ways; StackSplit moved half
  (7 wood: 3-4 each way); InventorySplit worked.
- **Unverified difference StackTransfer vs InventoryTransfer**: with one wood stack both moved
  everything. (Vanilla: ctrl+click moves every stack of the item.)
- The destination inventory of a transfer into a furnace/assembler is chosen by the server
  (wood went to fuel). Source/inventory ids of other furnace slots (ingredient 2, result 3)
  were not captured.

```python
client.act(P.ACTION["OpenGui"])                                       # chest selected
client.act(P.ACTION["StackTransfer"], loc(wood, wood_slot), 0)        # own -> chest
client.act(P.ACTION["StackTransfer"], loc(wood, 0, source=4), 0)      # chest slot 0 -> own
client.act(P.ACTION["StackSplit"], loc(wood, 0, source=4), 0)
```

## 4. Build (66)

Layout (12 bytes for a click): **netproto.py has none** (proposal in section 13).

| field | type | seen |
|---|---|---|
| x | i32 | building centre, tiles x 256 |
| y | i32 | |
| direction | u8 | 16-step: north 0, east 4, south 8, west 12 |
| flag | u8 | 0. If 1: u8 present + 2 x i32 follow (never sent) [DECOMP] |
| extra | u8 | 0 |
| options | u8 | 0x10 on every GUI click; bit 7 = BlueprintParameters follow [DECOMP `BuildParameters::save` 0x20b92a0] |

- Position is the **snapped** centre: the 2x2 furnace at `x = 26.0, y = -40.0` (rec 58 off 15
  tick 4244, data `00 1a 00 00 | 00 d8 ff ff | 00 00 00 10`), the 1x1 chest at `24.5, -39.5`
  (rec 64 tick 4572), the 2x2 drill at `54.0, 13.0` (rec 120 tick 8562). [CAPTURE]
- **Direction**: the drill, after one R in hand, is built with direction **4** (rec 120).
  R in hand is client-only: no action is sent for it (nothing between rec 118 and rec 120
  except the selection). [CAPTURE] One R = +4, so 4 / 8 / 12 for rotating machines.
- The item comes from the cursor: `CursorTransfer` (pick) -> `CloseGui` -> `Build`.
- **`StopDragBuild (50)` follows as action #1 of the same closure** in all three
  (off 29, same tick). [CAPTURE] [PROBE]: a bot can omit it; furnace, chest and drill were all
  built without it, and without any `SelectedEntityChanged` before.
- After the click the client re-selects (next tick `SelectedEntityChangedVeryClose` lands on the
  new building: rec 59/65/121). [CAPTURE]
- A drill needs ore under it: the GUI refused to place it on bare ground (red ghost, no action
  sent). [SEEN] [PROBE] verified the direction byte in server memory (Entity+0x118 = 4).

```python
client.act(P.ACTION["Build"], fx(26.0), fx(-40.0), 0, 0, 0, 0x10)      # 2x2 at a tile corner
client.act(P.ACTION["Build"], fx(24.5), fx(-39.5), 0, 0, 0, 0x10)      # 1x1 at a tile centre
client.act(P.ACTION["Build"], fx(54.0), fx(13.0), 4, 0, 0, 0x10)       # drill facing east
```

Unverified: blueprint builds, drag building (rows of belts), what the server does with a
position it cannot build on (this probe never sent one).

## 5. Craft (83)

`u16 recipe id, u32 count`. rec 53 off 15 tick 3891: `01 00 | 01 00 00 00` = wooden-chest x1
(left click on the recipe in the character screen's crafting panel). [CAPTURE]
[PROBE] `Craft(recipe, 1)` took 2 wood and produced a chest after ~0.5 s. Shift-click (5) and
ctrl-click were not exercised, nor CancelCraft (91, [DECOMP] `u16 queue index, u32 count`).

```python
client.act(P.ACTION["Craft"], recipes["wooden-chest"], 1)
```

## 6. FastEntityTransfer (264): ctrl+click an entity

`u8`: **1** = move the hand stack into the selected entity, **0** = take from it (empty hand).

- Insert: rec 97 off 15 tick 6447 data `01` (wood in hand, furnace selected). [CAPTURE]
  Take: rec 98 tick 6547 data `00`, sent although the furnace had nothing the client could
  take (fuel is not taken). [CAPTURE]
- [PROBE] With **half** the stack in hand (3 of 6 wood) the server moved the hand stack **and
  the rest of that item from the inventory** (0 left). [SEEN] the same in the GUI run (an
  11-wood stack, half in hand, all of it ended in the furnace).
- [PROBE] `FastEntityTransfer(0)` on a furnace holding only fuel: accepted, nothing moved.
- Sequence in the capture: `SelectedEntityChangedVeryClose` (rec 96, tick 6422), then
  FastEntityTransfer 25 ticks later (tick 6447). The selection must come first.

```python
client.act(P.ACTION["SelectedEntityChanged"], fx(x), fx(y))
client.act(P.ACTION["FastEntityTransfer"], 1)
```

FastEntitySplit (267, ctrl+right-click): not exercised.

## 7. DropItem (65)

`MapPosition` (i32 x, i32 y; tiles x 256): **the pointer's world position**, not a snapped one.
rec 90 off 15 tick 6143 data `02 1a 00 00 | 00 d8 ff ff` = (26.0078125, -40.0), the pointer on
the furnace's centre. [CAPTURE] Key Z (needs to be held ~0.1 s in xdotool). [PROBE] with the
stack in hand it dropped **one** item (7 wood -> 6 after `ClearCursor`).

```python
client.act(P.ACTION["DropItem"], fx(x), fx(y))
```

## 8. RotateEntity (265)

`u8`: **0** = R, **1** = shift+R (reverse). Acts on the selected entity.

- rec 99 off 15 tick 6650 data `00`; rec 100 tick 6714 data `01`. The client sends it **even over
  a stone furnace**, which cannot rotate: no client-side filtering. [CAPTURE]
- Effect on a burner drill: +4 per R (4 -> 8 -> 12), -4 per shift+R; direction byte at
  Entity+0x118. [PROBE] (and the GUI run read the same byte). The drill was selected first.
- No `SelectedEntityChanged` in the same verb window when the pointer had not moved off the
  entity. [CAPTURE]

```python
client.act(P.ACTION["SelectedEntityChanged"], fx(x), fx(y))
client.act(P.ACTION["RotateEntity"], 0)     # clockwise; 1 = counter-clockwise
```

## 9. BeginMining (2), StopMining (3)

No data. Right button held on the selected entity (tree, furnace, chest, drill).

- Tree: `SelectedEntityChangedRelative` rec 32 tick 2938, `BeginMining` rec 33 tick 2956 (18 ticks
  later), `SelectedEntityCleared` rec 34 (the tree vanished), `StopMining` rec 35 tick 3137
  (button released). Buildings: rec 103-110, same pattern. [CAPTURE]
- [PROBE] reach: a tree 2.69 tiles away was mined (+4 wood), trees at 3.6 and 4.1 tiles were
  not (the character's resource reach is 2.7); placed buildings were mined from 2.6, 2.8,
  3.1 and 5.3 tiles. Mining a furnace/chest/drill returns the building.
- The selection is **not** repeated while holding.

```python
client.act(P.ACTION["SelectedEntityChanged"], fx(x), fx(y))
client.act(P.ACTION["BeginMining"]); time.sleep(3.0); client.act(P.ACTION["StopMining"])
```

## 10. ClearCursor (11), Pipette (88), AcknowledgeTechnology (54)

- **ClearCursor**: no data. Q with a stack in hand (rec 26 tick 2489; rec 91 tick 6212).
  The stack returns to the inventory. [CAPTURE] With a *ghost* cursor (after Pipette) Q sends
  nothing. [SEEN]
- **Pipette (88)**: Q over an entity with an empty hand. rec 101 off 15 tick 6767:
  `04 57 00 00 00 00 00 01 00 00` (10 bytes; the first 3 = signal type 4 + the stone-furnace
  *entity* id 0x57). Layout beyond that is [DECOMP] (`PipetteData::save` 0x20b9900:
  SignalID, u16, u16, u8, u8, u8); a bot does not need it.
- **AcknowledgeTechnology (54)**: no data; sent when the technology screen (T) is first
  opened (rec 111 tick 7265).

## 11. SelectedEntityChanged* variants: what the real client sends

The real client **never sends the precise `SelectedEntityChanged (87)` nor `...VeryClosePrecise
(252)`**. It sends only (all [CAPTURE]):

| id | name | data | seen |
|---|---|---|---|
| 251 | SelectedEntityChangedVeryClose | u8 | 13 times, e.g. rec 25 `00`, rec 59 `ac` |
| 253 | SelectedEntityChangedRelative | u32 | twice: rec 32 `1d dd ad 1a`, rec 119 `83 35 83 1c` |
| 10 | SelectedEntityCleared | none | 13 times: when a GUI opens, the pointer leaves, or the target vanishes |

Decoding (`live/netverbs_decode.selected_position`, [DECOMP]
`SelectedEntityChangedData::getMapPosition` 0x2559830 **plus [INFERRED] the reference**): both
are offsets from `ref` = **the previously decoded selected position** the server keeps for the
player (not the character, not the pointer):

- Relative u32: high i16 = dx, low i16 = dy, in 1/256 tile, added to `ref`.
- VeryClose u8: high nibble = x, low nibble = y; position = `floor(ref) - 8 + nibble + 0.5`
  (the 16 x 16 tile window around `ref`, tile centres).
- Start: `ref = (0, 0)`; the client's first selection (rec 25, data `00`) decodes to (-7.5, -7.5).

Evidence that this is right, all from the fixture (`test_selection_reference_is_the_previous_selected_position`):
the chain starting at (0,0) gives for the first Relative (19.176, -42.387) = the tree the script
pointed at (19.1875, -42.375); and the selections right after the three Builds are (25.5, -40.5)
inside the furnace at (26, -40), (24.5, -39.5) = the chest exactly, (53.5, 12.5) inside the
drill at (54, 13). The client picks the encoding whose decoded point lies on the entity under
the pointer.

**A bot should send the MapPosition variant `SelectedEntityChanged (87)`**: it needs no
reference and [PROBE] worked for tree, chest, furnace and drill. (It is a different action id
from what the GUI sends, but the server accepts it: PROTOCOL.md section 0.5 already mined with it.)

**Tick order the real client produces** (all [CAPTURE]):

| verb | what precedes it |
|---|---|
| Build | nothing (the pointer is on open ground); `StopDragBuild` same tick; selection refresh next tick |
| OpenGui / FastEntityTransfer / RotateEntity / BeginMining | a `SelectedEntityChanged*` in an **earlier** tick when the pointer moved onto the entity (18-26 ticks before the verb here: the script's 0.3 s dwell; never the same tick); none when it was already selected |
| DropItem | the position is inside the action; the client had selected the furnace before |
| Craft, CursorTransfer, CursorSplit, *Transfer, *Split, ClearCursor, OpenCharacterGui, CloseGui | no selection action; they never depend on it |
| OpenCharacterGui / OpenGui | `SelectedEntityCleared` in the next tick |

## 12. StartResearch (97): NOT captured

`u16 technology id` [DECOMP]; netproto already has `("u16",)`.

The GUI client **cannot send it on a fresh freeplay game**, so there is no capture. Observed
([SEEN], screenshots of the technology screen): every technology that is available is a
*trigger* technology ("researched by performing an action that the technology defines": Electronics =
craft 10 copper plates, Steam power = craft 50 iron plates, Automation science pack = craft a lab);
everything else, including Automation, says "Some prerequisite technologies are not researched,
and are not queued for research" and the Start button does nothing. Pressing Start sends no
action: the only action from opening the screen was `AcknowledgeTechnology`.

[PROBE] `StartResearch(1)` sent by NetClient was echoed by the server in its closure and did
**not** get the client kicked or a log warning, so the u16 length is at least consistent with
the server's parser (a wrong length would desync the rest of the closure). That the research
actually starts is **unverified**. To capture it for real: get 10 copper plates, 50 iron plates
and a lab through the GUI (hand mining + furnaces), then start "automation".

Technology ids: `PrototypeList<TechnologyPrototype>` (not resolved yet in `servermem`).

## 13. Proposed netproto.py additions

Three layouts are missing; everything else the bot needs is already in `ACTION_LAYOUTS` (checked:
StackTransfer/InventoryTransfer/StackSplit/InventorySplit `("item_loc","u8")`, Craft
`("u16","u32")`, FastEntityTransfer/RotateEntity/FastEntitySplit `("u8",)`, DropItem
`("i32","i32")`, SelectedEntityChanged `("i32","i32")`, VeryClose `("u8",)`, Relative
`("u32",)`, StartResearch `("u16",)`, CloseGui `("u8",)`). Add after the `ACTION_LAYOUTS` literal:

```python
ACTION_LAYOUTS[ACTION["CursorTransfer"]] = (_ITEM_LOC,)
ACTION_LAYOUTS[ACTION["CursorSplit"]] = (_ITEM_LOC,)
# Build: x, y (tiles * 256), direction (0/4/8/12), flag (0), extra (0), options (0x10).
# With flag 1 or options bit 0x80 the real format has more (see LAN_VERBS.md section 4).
ACTION_LAYOUTS[ACTION["Build"]] = ("i32", "i32", "u8", "u8", "u8", "u8")
```

and `# Pipette: ten bytes, layout undecoded` stays unregistered (the decoder in
`live/netverbs_decode.py` handles it). Tested against the capture bytes:
`test_netproto_codec_round_trips_the_real_bytes` and
`test_whole_heartbeat_round_trips_with_the_proposed_layouts`.

PROTOCOL.md section 6 corrections: 76/77 and 78/81/89/90 are right as written (same
`item_loc`); 66 Build is `i32 x, i32 y, u8 direction, u8 flag, [flag==1: u8 + 2xi32], u8,
u8 options, [options & 0x80: BlueprintParameters]`, direction 16-step; FastEntityTransfer
`u8` = 1 insert / 0 take; RotateEntity `u8` 1 = reverse; DropItem is the pointer position.
Section 8: all of the above except StartResearch are now exercised.

## 14. Reproducing

```
# capture (real GUI client on a private Xvfb; ~3 min): server, proxy, client, xdotool
PYTHONPATH=. python tools/netcap_verbs.py --display :72 --server-port 34312 --proxy-port 34313
PYTHONPATH=. python tools/netcap_verbs.py --cut <run>/session.fcap <run>/events.json \
    tests/fixtures/netcap-verbs.fcap tests/fixtures/netcap-verbs-events.json
# the same verbs from NetClient, effects read from server memory (~2 min)
PYTHONPATH=. python tools/netbot_verbs_probe.py --port 34314
```

GUI constants the capture script uses (1280x720 window, 48.13 px/tile, character at the window
centre): character-screen slot 0 at (341, 241), pitch 31; wooden-chest recipe (668, 270);
chest slot 0 (668, 357); furnace fuel slot (668, 402); technology search (425, 378).
