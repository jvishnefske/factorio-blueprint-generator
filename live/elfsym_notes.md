# elfsym survey of the Factorio 2.0.77 binary

Source: `/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/bin/.factorio-wrapped`

- Total named, nonzero-value symbols loaded by `SymTab.load`: **190,778**
  (raw `.symtab` has 191,913 entries; the rest are nameless/value-0 entries we skip).
- `min_load_vaddr` (smallest PT_LOAD p_vaddr): **0x0** — PIE with zero base, so
  runtime address = maps load base + symbol value directly.

## Headline finding for the tick hunt

There is **no static global holding the game tick**. All `(?i)tick` OBJECT hits
are either RTTI (`_ZTS/_ZTI/_ZTV` typeinfo/vtables mentioning `MapTick`),
OpenSSL session-*ticket* strings, or SDL joy*stick* state. The tick counter
lives inside a heap-allocated game-state object; the practical route is to
break/trace tick-handling functions (plenty exist, e.g. the `MapTick`-taking
methods below) or diff heap memory as memscan already does, then use
`addr_to_sym` to confirm pointers back into the binary.

## OBJECT symbols matching (?i)tick (RTTI and switch tables excluded)

| name | value | size | note |
|---|---|---|---|
| `_ZL8MAX_TICK` | 0xebfde8 | 8 | rodata constant `MAX_TICK` (static MapTick limit) |
| `tls_process_new_session_ticket.nonce_label` | 0xd857d0 | 11 | OpenSSL, not game |
| `tls_construct_new_session_ticket.nonce_label` | 0xd85ebd | 11 | OpenSSL, not game |
| `SDL_update_joysticks` | 0x3cc046c | 1 | SDL, not game |
| `ticks_started` | 0x3cc4fc0 | 1 | SDL timer init flag, not game tick |
| (plus ~20 SDL `*joystick*` state vars at 0x3c1c7a0–0x3cc4fc0) | | | |

RTTI hits worth knowing exist (type names only, not data): `_ZTSN10MovableAny7WrapperI7MapTickEE`,
`_ZTS24SkippedTickClosureAction`, `_ZTS33OneTickLatencyInputActionProvider`,
`CrashHook<LuaEventDispatcher::dispatch(MapTick)>` typeinfo at 0xe602a0.

## OBJECT symbols matching (?i)gamestate

| name | value | size |
|---|---|---|
| `_ZN13AsteroidChunk24nonGameStateIndexCounterE` | 0x3cb74b8 | 2 |

All other 19 hits are RTTI for `GameStateAdapter`, `PlayerBasedGameStateAdapter`,
`CharacterBasedGameStateAdapter`, `CarGameStateAdapter`, `GameStateManualBuilder`
(vtables at 0x3775670, 0x399baf0, 0x399d6c0, ...) — these vtable addresses are
useful for identifying heap objects by their vtable pointer.

## OBJECT symbols matching (?i)(position.*player|player.*position)

24 hits, **all RTTI type-name strings** (`_ZTS...`) for lambdas in
`CursorRenderer::renderSelection(... Player ... MapPosition ...)` (0xe05b43),
`CameraBase::CameraBase(Player*, Entity*, Surface*, MapPosition ...)` (0xe0aa97),
`ScriptObjectGuiBase<ScriptPosition>(Player ...)` (0xe49143). No data symbols.

## OBJECT symbols matching (?i)(updat.*tick|tick.*count)

| name | value | size |
|---|---|---|
| `SDL_update_joysticks` | 0x3cc046c | 1 |
| `SDL_joystick_player_count` | 0x3cc4f60 | 4 |

(third hit is an RTTI switch table; nothing game-side)

## Other useful statics spotted

| name | value | size | note |
|---|---|---|---|
| `_ZN13GlobalContext12headlessModeE` | 0x3c27460 | 1 | bool, easy live-read sanity check |
| `_ZN13GlobalContext10globalSeedE` | 0x3c279ec | 4 | |
| `_ZN8Scenario19loadingUpdatingFlagE` | 0x3c27461 | 1 | adjacent to headlessMode |
| `_ZN8MainLoop3runE...` (FUNC) | 0x31a9890 | 12889 | the main loop body |
