# Factorio 2.0.77 multiplayer protocol, as needed by a headless bot

Target: `/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/bin/.factorio-wrapped`
(x86-64 PIE, full `.symtab`). Code: `live/netproto.py` (codec), `live/netclient.py`
(protocol-only client), `live/udpproxy.py` (logging proxy), `live/netserver.py`
(pristine server), `live/servermem.py` (state from the server's memory).

**Labels.** Every claim carries one:

- **[CAPTURE]**: VERIFIED BY CAPTURE. Seen in `tests/fixtures/netcap-session.fcap`
  (the real GUI client joining our pristine server through the proxy;
  `tools/netcap_session.py`) and/or in a live experiment of `live/netclient.py`
  against the real server (`tools/netbot_spike.py`, its `--probe-*` modes). Live
  experiments are named as such.
- **[DECOMP]**: FROM DECOMPILATION ONLY. Read from the serialisers; not exercised
  on the wire.

**Addresses** are ELF symbol values (`python live/elfsym.py <elf> <name>`; PIE, zero
base). The Ghidra project (`tools/ghidra/`) loads the image at 0x100000, so Ghidra
addresses are these + 0x100000. Decompiled text is not in the repo (licensing). It
is regenerated with `tools/ghidra/DecompileNamed.java` from the name lists in
`tools/ghidra/names_protocol*.txt`. The claims were first read from a
no-analysis import. All 91 listed functions were then decompiled again from the
fully auto-analysed project (4454 s of analysis), and spot checks agree: the header
type mask, the heartbeat flags, the client-forbidden action bitmask with its
"can't be used by a client, disconnecting him" log, "Received wrong tick closure",
and the client-side "crc test (%s) failed" in `handleCrcCheck`.

---

## 0. The key question: can a bot that never simulates stay connected?

**Answer: yes, it works. No CRC is needed, and none can be sent.** Factorio 2.0.77
detects desyncs **on the client**. The server never asks a client for a state hash,
so a client that never simulates is never caught. Verified end to end: the
protocol-only client stayed 300 s on the real headless server, then walked, steered
to a tree and mined it, all checked in the server process's memory (§0.5).

### 0.1 (a) Is a CRC in ClientToServerHeartbeat mandatory? Omitted, zero, echoed?

- The ClientToServerHeartbeat has **no CRC field**. Its layout is flags, sequence
  number, tick closures, next-server-tick, synchronizer actions and heartbeat
  requests (§4). [DECOMP] `ClientToServerHeartbeatMessage::save` 0x28e8e70,
  `Heartbeat::saveBase` 0x28ea4a0. [CAPTURE] all 3964 client heartbeats decode
  with that layout and re-encode byte-identically.
- CRCs travel **server → client** as input actions inside the server's tick
  closures. Every tick, the server's closure for tick T carries
  `CheckCRCHeuristic` (type 82) from player 0xFFFF (the server) with
  `(crc u32, crcTick = T-1)`. [CAPTURE] 4035 of them in a 67 s session, every one
  with crcTick = T-1. In the same session the client sent **zero** CRC actions.
- The comparison runs on whoever *executes* the action, i.e. every client.
  `GameActionHandler::checkCRC` 0x30cfce0 / `checkCRCHeuristic` 0x30cfcc0 →
  `handleCrcCheck` 0x30d1630 look the tick up in the local CRC history and compare.
  On mismatch they log `"Multiplayer desynchronisation: crc test (%s) failed for
  crcTick(%s) serverCRC(%u) localCRC(%u)"` (.L.str.930 @0xf993cc) and set a
  desync flag. The client then reports itself with the `PlayerDesynced`
  synchronizer action, handled by `ServerMultiplayerManager::receivePlayerDesynced`
  0x29fbab0. [DECOMP]
- A client **must not** send a CRC: `ServerSynchronizer::receiveHeartbeatMessage`
  0x2a1f2a0 kicks a peer that sends any of these types: GameCreatedFromScenario 41,
  ForceFullCRC 52, CheckCRCHeuristic 82, CheckCRC 94, SingleplayerInit 23,
  MultiplayerInit 24, DisconnectAllPlayers 25, PlayerJoinGame 153,
  PlayerAdminChange 154, ServerCommand 199, ReloadScript 209,
  ReloadScriptDataTooLarge 210, SetAllowCommands 270, SetResearchFinishedStopsGame 271
  (bitmask test before the log line). [DECOMP] Live probe for CheckCRC
  (`netbot_spike.py --probe-crc`): the server logged `Received input action from
  peer (1) [340 0 CheckCRC] which can't be used by a client, disconnecting him`
  and dropped us. [CAPTURE]

So: **omitted** is the only valid mode and is what the real client does. **Zero**
or **echoed** cannot even be expressed except as a CheckCRC action, which gets the
client kicked.

### 0.2 (b) Can a client that never simulates stay connected with valid tick closures?

Yes. What the server actually polices (`ServerSynchronizer::receiveHeartbeatMessage`
0x2a1f2a0; its only "disconnecting him" log lines) [DECOMP]:

1. `Received wrong tick closure (%s) instead of (%s)`: per peer, closures must
   come in strictly consecutive ticks, except for ticks the client said it will
   skip (§4.4). [CAPTURE] Two of our early bugs triggered exactly this, with the
   expected and received ticks in the server log.
2. `Received input action (type %s) ... with playerIndex (%u) while the peer has
   playerIndex (%u)`: actions must carry the peer's own player index.
3. `... which can't be used by a client` (list above).
4. The same player-index check for input action segments.

Nothing checks game state. Live (`netbot_spike.py --stay 300`, final client,
report `runs/srv-20261214-093152-282564/netbot-spike-report.json` under the scratch
root) [CAPTURE]: joined, 300 s of heartbeats with one empty closure per tick, 18969
server heartbeats received, 18964 server CRC actions ignored, 3 SkippedTickClosure
handled, no drop. A StartWalking then moved the character, the bot mined a tree,
and the server log shows no desync or warning before our own leave. (An earlier
300 s run with the first client version also passed: 18406 heartbeats.)
Pausing our heartbeats for 5 s and 20 s (`--probe-stall`) did **not** get us
dropped either. The server skipped our closures (SkippedTickClosure ×297 / ×362),
we answered per §4.4, and play continued. [CAPTURE]

### 0.3 (c) What does the server require during map loading?

Only the **state reports** (`ClientChangedState` synchronizer actions) in order:
ConnectedWaitingForMap → ConnectedDownloadingMap → ConnectedLoadingMap →
TryingToCatchUp → WaitingForCommandToStartSendingTickClosures. The server answers
the last with `ClientShouldStartSendingTickClosures(tick)`, and the client then
reports InGame. [CAPTURE] the real client's sequence, with the server log echoing
each `received stateChanged peerID(1) oldState(..) newState(..)`.

The server does **not** check that the map was downloaded or loaded. Live probe
(`NetClient(download_map=False)`) [CAPTURE]: 0 TransferBlocks fetched, all five
transitions sent in one heartbeat. The server logged them all in tick 37 and
accepted InGame at tick 39, and a StartWalking then moved the character 6.2 tiles
in the server's memory. There are no per-block acks: block requests are idempotent
and the client simply re-requests what is missing (§3). [CAPTURE] 1671 requests
for 1637 blocks.

### 0.4 (d) Server settings

No setting is needed to relax desync handling: desync handling is client-side, so
there is nothing on the server to relax. What the bot does need
(`live/netserver.py: server_settings`):

- `require_user_verification: false`: the bot sends empty `server_key` /
  `server_key_timestamp` and no password. [CAPTURE] accepted with those empty.
- `afk_autokick_interval: 0` (no AFK kick for an idle bot) and `auto_pause: false`
  (the map ticks while only bots are connected). [DECOMP: setting names from
  `MultiplayerHostSettings::load` 0x3282d40; not separately probed]
- `max_upload_in_kilobytes_per_second: 0`, `minimum_latency_in_ticks: 0`: the
  defaults; our runs used them. Latency then adapts per peer (§4.5).
- Ignore `ignore_player_limit_for_returning_players`; it does not matter for a
  private localhost server.

### 0.5 Pristine and state-from-memory

The server is `factorio --start-server <copy> --server-settings ... --port N --bind
127.0.0.1` with **stdin = /dev/null**, so no console command can ever reach it.
There are no mods beyond the shipped four. Every live run ends with
`oracle.assert_pristine` over the server's logs: **passed** in every run reported
here. [CAPTURE]

State comes from the server process (`live/servermem.py`, read-only
`/proc/<pid>/mem`). It finds objects by vtable pointer
(`load_base + _ZTV9Character + 16`, `_ZTV4Tree + 16`). The Entity+0x48 prototype
pointer, the Entity+0x50 MapPosition, the Character+0x3c0 main inventory and the
`PrototypeList<…>::indexToPrototype` ids are the same layouts STATE.md verified on
the GUI client. They hold on the server unchanged. [CAPTURE] Live results
(`netbot_spike.py`):

- StartWalking(1,0) for 61 ticks → +9.0547 tiles east (0.15 tiles/tick), y unchanged.
- Closed-loop steering on the memory pose to the nearest of 8630 trees (41 tiles),
  then SelectedEntityChanged(tree MapPosition) + BeginMining → wood 1 → 5. The tree
  entity is gone from memory.

---

## 1. Wire primitives

All little-endian. [DECOMP] `Serialiser`/`Deserialiser`; [CAPTURE] every captured
datagram round-trips through `live/netproto.py`.

| name | encoding |
|---|---|
| `opt_u16` | one byte, or `0xff` then u16 (SpaceOptimized) |
| `opt_u32` | one byte, or `0xff` then u32 |
| `str` | `opt_u32` length + bytes (`SerialiserHelper::saveValue<std::string>`) |
| `MapPosition` | 2 × i32, tiles × 256 |
| `vector<T>` | `opt_u32` count + elements (some vectors of u16 use an `opt_u16` count, e.g. the one in ConnectionAcceptOrDeny) |

## 2. Datagram header

`NetworkMessageHeader::save` 0x28ce180, `UnparsedNetworkMessage::setupHeaderFromDeserialiser`
0x28cc8f0. [DECOMP]; every field below is [CAPTURE].

```
u8   bits 0-4 type (NetworkMessageType, < 19)
     bit 5    random noise (xorshift; receiver ignores)
     bit 6    fragmented
     bit 7    last fragment
[u16 message id (15 bits) | 0x8000 = "confirms follow"]
        present for types 2 and 4, and for every fragmented message
[opt_u16 fragment number]                  if fragmented
[u8 n (<= 5), n × u32 confirmed ids]        if the 0x8000 bit was set
```

The server's reliable replies (ConnectionRequestReply, ConnectionAcceptOrDeny) are
single-fragment messages (`0xc3`/`0xe5`: fragmented + last) that carry the id they
confirm. The real client never sends confirms. Heartbeats and block transfers carry
no id. [CAPTURE] Reassembly of multi-fragment messages
(`TransmissionControlHelper::receive` 0x28ca690) was needed once a heartbeat outgrew a datagram: see 9.

NetworkMessageType ids (emulated `NetworkMessageType::str` 0x28cd650,
`tools/ghidra/enumstr.py`) [DECOMP], those marked ✓ seen [CAPTURE]:
0 Ping, 1 PingReply, 2 ConnectionRequest ✓, 3 ConnectionRequestReply ✓,
4 ConnectionRequestReplyConfirm ✓, 5 ConnectionAcceptOrDeny ✓,
6 ClientToServerHeartbeat ✓, 7 ServerToClientHeartbeat ✓, 8 GetOwnAddress,
9 GetOwnAddressReply, 10 NatPunchRequest, 11 NatPunch, 12 TransferBlockRequest ✓,
13 TransferBlock ✓, 14 RequestForHeartbeatWhenDisconnecting ✓, 15 LANBroadcast,
16 GameInformationRequest, 17 GameInformationRequestReply, 18 Empty.

## 3. Handshake, join and map transfer

```
C>S 2 ConnectionRequest           id 0   version, u32 client_request_id
S>C 3 ConnectionRequestReply      id 0, confirms [0]   version, client_request_id,
                                                       u32 server_request_id, u16 508
C>S 4 ConnectionRequestReplyConfirm id 1  ids, username, checksums, mods (below)
S>C 5 ConnectionAcceptOrDeny      id 1, confirms [1]   status 0 = accepted, peer id,
                                                       sequence numbers, server mods
S>C 7 heartbeat  NewPeerInfo(username) for the new peer, closures continue
C>S 6 heartbeat  ClientChangedState(ConnectedWaitingForMap)
S>C 7 heartbeat  MapSavingProgressUpdate…, SavingForUpdate, MapReadyForDownload(size, aux, crc, tick, …)
C>S 6 heartbeat  ClientChangedState(ConnectedDownloadingMap) + MapDownloadingProgressUpdate
C>S 12 TransferBlockRequest(u32 n) … S>C 13 TransferBlock(u32 n, 503 bytes)
C>S 6 heartbeat  ClientChangedState(ConnectedLoadingMap), (TryingToCatchUp),
                 (WaitingForCommandToStartSendingTickClosures) + progress updates
S>C 7 heartbeat  ClientShouldStartSendingTickClosures(tick T0); PlayerJoinGame in a closure
C>S 6 heartbeat  ClientChangedState(InGame); closures from T0 on
```

[CAPTURE] the whole sequence, including field values cross-checked with the
server log: `nextHeartbeatSequenceNumber(1655) adding peer(1)` = AcceptOrDeny
`first_sequence_number`; `size(822895) auxiliary(134) crc(2001472571)` =
MapReadyForDownload fields.

- **ConnectionRequest** (`ConnectionRequestMessage::save` 0x28cf1f0):
  `ApplicationVersion` (`::save` 0x1614ef0: `opt_u16` major, minor, sub, `u32`
  build), then `u32 client_request_id`. 2.0.77 sends `2, 0, 77, 84539`. [CAPTURE]
- **ConnectionRequestReply** (0x290ea30): version, client_request_id,
  server_request_id, `u16` 508 (the TransferBlock datagram size). [CAPTURE]
- **ConnectionRequestReplyConfirm** (0x290e860): `u32` client_request_id,
  `u32` server_request_id, `u32` instance id (random per client), `str` username,
  `str` password hash, `str` server key, `str` server key timestamp, `u32` core
  checksum, `u32` prototype checksum, `vector<ModID>` (`str` name, 3 × `opt_u16`
  version, `u32` crc), startup mod settings `PropertyTree`
  (`PropertyTree::saveInternal<Serialiser>` 0x1de89f0: u8 type, u8 any-type flag,
  value; an empty dictionary is `05 00 00000000`). [CAPTURE]. Values for this
  install (constants in `netclient.py`, test-pinned to the capture): core
  0xF99EB575, prototypes 0xC472F368, mods base/elevated-rails/quality/space-age
  2.0.77 with crcs 0x70059C86 / 0x04317902 / 0x441A8746 / 0x5A0AE76B. These are the
  **version and mod check fields**. A mismatch is refused with a
  ConnectionRequestStatus such as ModsMismatch, CoreModMismatch,
  ModStartupSettingMismatch, PrototypeChecksumMismatch, UserVerificationMissing or
  PlayerLimitReached (names from the same string table, slots 358–372) [DECOMP;
  refusals not probed].
- **ConnectionAcceptOrDeny** (0x290df60): `u32` client_request_id, `u8` status,
  `str` server name, 2 × `str`, `u8`, `opt_u32`, `u32`, `u64` 0, `str` "<server>",
  `u8`, `vector<opt_u16>`, peers (`opt_u32` n × {`opt_u16` peer id, `str` name,
  `u8` flags + one byte per set flag bit}), **`u32` server's next heartbeat
  sequence**, **`u32` the client's first heartbeat sequence**, **`u16` assigned
  peer id**, server mods, startup settings, `u16`. [CAPTURE] bold fields
  (cross-checked with the server log and the client's next heartbeat); the unnamed
  fields are [DECOMP] layout only.
- **Map transfer**: MapReadyForDownload (synchronizer action 5;
  `SynchronizerAction::load` 0x290bd10 case 5) = `u64` size, `u64` aux size,
  `u32` crc, `u64` tick, `u32`, `u32`, `u8`, `u8`, then `map<str,u32>` (script
  checksums, e.g. "level"), `map<str, ScriptRegistrations>`
  (`ScriptRegistrations(Deserialiser&)` 0x290cbc0: `vector<u32>` events,
  `vector<u64>`, `vector<u64>`, 3 × u8), `map<str, vector<str>>`. [CAPTURE] Blocks
  are `ceil((size+aux)/503)`, numbered from 0 (`TransferBlockMessage::save`
  0x28ee3d0, `blocksNeededFor` 0x28ee790). Concatenated and cut to size+aux, the
  first `size` bytes are a zip (`PK\3\4`, `mp-save-0/level-init.dat`). [CAPTURE]
  The announced crc is **not** crc32 of the file, the aux data, or both: on one
  template, crc32 of the file bytes was identical across runs while the announced
  crc differed every run. So it is most likely a game-state CRC. Unverified, and
  the bot does not need it.

## 4. Heartbeats

One heartbeat per tick each way. [CAPTURE] Steady state: S>C sequence +1 per server
tick, each with one closure; C>S sequence +1 per client tick, each with one closure
about 4–5 ticks ahead of the server.

```
u8  flags   0x01 heartbeat requests present
            0x02 tick closures present      0x04 exactly one closure
            0x08 every closure is empty     0x10 synchronizer actions present
u32 sequence number (per direction; start values from ConnectionAcceptOrDeny)
[closures]  0x02: (0x04 ? one : opt_u32 n ×) TickClosure
[u64 next_server_tick]          C>S only: the next server closure tick the client wants
[sync actions] 0x10: opt_u32 n × (u8 type + data, S>C: then u16 peer id)
[requests]  0x01: opt_u32 n × u32 sequence numbers to send again
```

[DECOMP] `ClientToServerHeartbeatMessage::save` 0x28e8e70,
`ServerToClientHeartbeatMessage::save` 0x290ade0, `Heartbeat::saveBase` 0x28ea4a0,
`loadBase` 0x290bbf0, `calculateSerialisationMaskBase` 0x28e7570. [CAPTURE] all
flags combinations that occur; 8005 heartbeats round-trip.

### 4.1 TickClosure

`TickClosure::save` 0x28ea620, `TickClosure(Deserialiser&, bool)` 0x290d100:
`u64 tick`, then, unless flag 0x08 (all empty) is set, `opt_u32 (n_actions << 1 |
has_segments)`, the n actions, and the segment vector if the bit is set. [CAPTURE]

### 4.2 InputAction in a closure

`opt_u16 type`, `opt_u16 player delta` (player index minus the previous action's,
mod 65536, the first relative to 0xFFFF: player 0 is written `01`, the server's
0xFFFF is `00`). Actions are sorted by player. Then data unless type < 61
(`InputAction::noData` 0x160f690: types 0–60 carry none). Data layout per type is
`InputAction::saveUnion` 0x20b82c0, a switch on type − 61. [DECOMP]; [CAPTURE] for
the types listed as captured in §5.

### 4.3 Segments

Large actions are split (`saveVector<InputActionSegment>` 0x28ea880): `opt_u16`
type; for types 104, 132, 145, 146, 199, 207, 209, 335 also `u32` id, `opt_u16`
player, `opt_u32` index, `opt_u32` count; then `str` payload. [DECOMP]; [CAPTURE]
one UpdateBlueprintShelf segment at join. The bot never needs to send one.

### 4.4 Skipped closures (the server ran our tick without us)

S>C `SkippedTickClosure(u64 tick)` (peer 0). The client answers **each** skip with
`SkippedTickClosureConfirm(t)` for its **next unsent tick t and never sends t**;
otherwise closures stay consecutive. [CAPTURE] real client: skip 2768 →
heartbeat with closure 2771 and confirm 2772, and 2772 is the one tick missing
from its whole closure stream. Live probes: with this rule, 5 s / 20 s stalls are
survived. Jumping ahead instead gets `Received wrong tick closure (337) instead of
(287)`. [DECOMP] the server keeps a per-peer schedule of ticks to skip and
complains when a confirm names a tick already scheduled or one it is already
processing (log strings .L.str.21371/21372 in `receiveHeartbeatMessage`).

### 4.5 Latency

S>C `ChangeLatency(u8 ticks)`. The server adapts per peer (`mergeNextTickClosure`
0x2a01bb0 logs: "increasing latency … worstMeasuredLatencyLastPeriod", "decreasing
latency … buffer was always bigger", "increasing latency … skipped tick closures
and empty buffer"). [DECOMP] On an **increase by n** the client sends
`IncreasedLatencyConfirm(u64 t, u8 n)` and does not send ticks t … t+n−1.
[CAPTURE] real client: 4 → 5, confirm (3003, 1), tick 3003 never sent. Live, a
wrong answer gets `Received wrong tick closure (604) instead of (677)`.

### 4.6 Resend requests

Either side lists sequence numbers it missed in `requests`. The other side resends
that exact heartbeat. [CAPTURE] the server asked the real client for one heartbeat
during the map download, and it was resent verbatim. Honour requests only from
*new* (in-order) heartbeats. A stale request carried by a resent copy makes the
client resend old closures, which gets it kicked; our first 300 s run died of
exactly this. [CAPTURE]

### 4.7 Leaving

C>S heartbeat with `PeerDisconnect(u8 0)` + `ClientChangedState(DisconnectScheduled)`,
then `RequestForHeartbeatWhenDisconnecting` (type 14:
`u32` next client sequence, `opt_u32` n + raw u32 server sequence numbers) a few
times. The server confirms with `PeerDisconnect` for that peer and a PlayerLeaveGame
action. [CAPTURE]

## 5. Synchronizer actions

`u8` type + data (`SynchronizerAction::load` 0x290bd10; per-class `save`). In S>C
heartbeats each is followed by a `u16` peer id (the peer the action is about; 0 =
server). Names from emulated `SynchronizerActionType::str` 0x28b4860. [DECOMP];
[CAPTURE] where marked ✓.

| id | name | data |
|---|---|---|
| 0 | GameEnd | — |
| 1 | PeerDisconnect ✓ | u8 reason |
| 2 | NewPeerInfo ✓ | str username |
| 3 | ClientChangedState ✓ | u8 ClientMultiplayerStateType |
| 4 | ClientShouldStartSendingTickClosures ✓ | u64 first tick |
| 5 | MapReadyForDownload ✓ | §3 |
| 6/7/9/10/11 | Map loading / saving / downloading, catching-up, peer-dropping progress ✓ (not 11) | u8 (0–255) |
| 8 | SavingForUpdate ✓ | — |
| 12 | PlayerDesynced | — |
| 13/14 | BeginPause / EndPause | — |
| 15 | SkippedTickClosure ✓ | u64 tick |
| 16 | SkippedTickClosureConfirm ✓ | u64 tick |
| 17 | ChangeLatency ✓ | u8 |
| 18 | IncreasedLatencyConfirm ✓ | u64 tick, u8 increase |
| 19 | SavingCountDown | u64 tick, u32 |

ClientMultiplayerStateType (emulated `::str` 0x28b3ea0): 0 Ready, 1 Connecting,
2 ConnectedWaitingForMap, 3 ConnectedDownloadingMap, 4 ConnectedLoadingMap,
5 TryingToCatchUp, 6 WaitingForCommandToStartSendingTickClosures, 7 InGame,
8 DisconnectScheduled, 9 WaitingForDisconnectConfirmation, 10 WaitingForUserToSaveOrQuitAfterServerLeft,
11 Disconnected, 12 Failed, 13 InitializationFailed, 14 DesyncedWaitingForMap,
15 DesyncedCatchingUpWithMapReadyForDownload, 16 DesyncedSavingLocalVariantOfMap,
17 DesyncedDownloadingMap, 18 DesyncedCreatingReport, 19 InGameSavingMap.
[DECOMP]; 2–8 [CAPTURE].

## 6. Input actions the bot needs

Type ids: index into the 336-entry `const char*` table at .data.rel.ro 0x39efa38
(`live/netproto_names.py`). The server's own log code indexes the same table by
type (`receiveHeartbeatMessage`: `name = table[type]` for the player-index
warning), and the CheckCRC probe's log line `[340 0 CheckCRC]` printed name 94.
[DECOMP + CAPTURE]

Item / recipe / technology ids in action data are `PrototypeList<…>` indices.
Read them from the server's memory with `servermem.prototype_ids` (iron-gear-wheel
recipe = 218, wood item resolved and counted live). [CAPTURE]

Many actions act on the player's **selected entity**, so set it first with
SelectedEntityChanged(MapPosition). [CAPTURE for mining]

| id | name | data | status |
|---|---|---|---|
| 1 | StopWalking | — | [CAPTURE] client + live |
| 2 | BeginMining | — (mines the selected entity) | [CAPTURE] live: tree mined, +4 wood |
| 3 | StopMining | — | [CAPTURE] live (accepted) |
| 5 | OpenGui | — (opens the selected entity) | [DECOMP] |
| 6 | OpenCharacterGui | — | [CAPTURE] client (key E) |
| 61 | CloseGui | u8 (0 seen) | [CAPTURE] client |
| 65 | DropItem | MapPosition (the pointer's world position; drops ONE item of the cursor stack into the entity there) | [CAPTURE] `live/LAN_VERBS.md`; live: 1 item per action |
| 66 | Build | i32 x, i32 y (tiles × 256), u8 direction (16-step: N0 E4 S8 W12), u8 has_position2, [u8 + 2×i32], u8, u8 flags, [BlueprintParameters if flags & 0x80]; builds the cursor stack | [CAPTURE] (real client sends `00 00 10` after the direction) + live: furnace, chest, drill landed on the asked tile, drill built with direction 8 reads back 8 |
| 67 | StartWalking | f64 dx, f64 dy, length ≤ 1 (y grows south) | [CAPTURE] client keys d/s/a = (1,0)/(0,1)/(−1,0); live: +9.05 tiles; length > 1 → "Bad InputAction::StartWalking" |
| 68 | BeginMiningTerrain | MapPosition | [DECOMP] |
| 76/77 | CursorTransfer / CursorSplit | ClientItemStackLocation: item u16 (+ u8 quality 1 if non-zero), u64 0, u8 kind 0, u8 inventory 1 (character main), u16 slot, u8 source (**1** = player's own inventory, 4 = an opened entity; live: source 0 does nothing) | [CAPTURE] + live (stack reaches the cursor, `Character+0x4D8`) |
| 78 | StackTransfer | ClientItemStackLocation (`::save` 0x20b94e0, same shape as above) + u8 | [DECOMP] |
| 81 | InventoryTransfer | ClientItemStackLocation + u8 | [DECOMP] |
| 82 | CheckCRCHeuristic | u32 crc, u64 crc tick (server only) | [CAPTURE] |
| 83 | Craft | u16 recipe id, u32 count (crafts, not items) | [CAPTURE] + live (wooden chest from 2 wood in 0.75 s) |
| 86 | SetupAssemblingMachine (set recipe) | u16 recipe id, then u8 quality if id ≠ 0 | [DECOMP] + live (assembler recipe None → `iron-gear-wheel`) |
| 87 | SelectedEntityChanged | MapPosition | [CAPTURE] live (tree selected → mined) |
| 89/90 | StackSplit / InventorySplit | ClientItemStackLocation + u8 | [DECOMP] |
| 91 | CancelCraft | u16 queue index, u32 count | [DECOMP] |
| 94 | CheckCRC | u32 crc, u64 tick; **kicks a client** | [CAPTURE] live probe |
| 97 | StartResearch | u16 technology id (`PrototypeList<TechnologyPrototype>`: automation = 18) | [DECOMP]; the server accepts it, the GUI client cannot send it on a fresh game, effect see PROGRESS.md |
| 153 | PlayerJoinGame | opt_u16 peer, u16 player index, u8 mode, str name, u8, u8 (server only) | [CAPTURE] |
| 189 | LaunchRocket | u8 destination mode (5 = Space/orbit; 0 = vanilla no-op on Space Age), [target payload if mode ∈ 1..4], u8 flags, u8 with_player (`LaunchRocketData::save` 0x20bc670) | [DECOMP] + live (`(5, 0, 0)` on opened silo launches rocket) |
| 207 | ImportBlueprintString | str blueprint exchange string, u8 temporary (1 = clear on drop), u8, u8 (`ImportBlueprintStringData::save` 0x20bd350) | [DECOMP] + live (puts blueprint on cursor; `Build` stamps entity ghosts) |
| 233 | PlayerLeaveGame | u8 | [CAPTURE] |
| 251/252/253/254 | SelectedEntityChanged{VeryClose, VeryClosePrecise, Relative, BasedOnUnitNumber} | u8 / u16 / u32 / u64 | [DECOMP] |
| 264 | FastEntityTransfer | u8: 1 = the cursor stack into the selected entity, 0 = empty hand: take the entity's output (the u8 must equal "the cursor holds something") | [CAPTURE] + live (8 wood in, 8 wood out) |
| 265 | RotateEntity | u8 (1 = reverse; selected entity) | [CAPTURE] + live (drill 0 → 4 → 8) |
| 267 | FastEntitySplit | u8 | [DECOMP] |

The real GUI client also sends, at join, DisplayResolutionChanged (229: u32 w, u32
h, f64 scale), DisplayScaleChanged (288: 8 bytes), UpdatePlayerSettings (325: 8 × u8,
u32, u8) and an UpdateBlueprintShelf segment, and later PlayerVisitedPlanet (331:
u16). [CAPTURE] The protocol-only client sends none of them, and the server does
not mind. [CAPTURE]

## 7. Practical notes for a bot

- After joining a fresh freeplay map, the character does not respond to
  StartWalking for the first few seconds. At 2 s after InGame four walk commands
  moved nothing; at 10–12 s they all did. This is most likely the freeplay intro
  holding the character. Wait for movement in memory, closed loop. [CAPTURE]
- Keep heartbeats flowing from their own thread (`NetClient.start_background`).
  Blocking the loop is survivable (§4.4) but delays every action by the skipped
  ticks.
- An action is in effect when the server echoes it in its closure for the same
  tick (`NetClient.stats.echoed_actions`). [CAPTURE]
- Freeplay gives a joining player burner-mining-drill, stone-furnace and wood 1 in
  the main inventory, and no iron plates, so no craft is possible before mining.
  [CAPTURE]

## 8. Not verified

- Craft, SetupAssemblingMachine, Build, FastEntityTransfer, StackTransfer /
  InventoryTransfer, RotateEntity, OpenGui, StartResearch: layouts are [DECOMP]
  only. None was sent live. (Craft needs materials the freeplay join does not give.)
- Multi-fragment message reassembly, Ping, NAT, LAN broadcast, GameInformation
  messages: not decoded.
- What the announced map crc is; the unnamed AcceptOrDeny fields; the meaning of
  ScriptRegistrations' u64 lists.
- Connection refusals (wrong mods / checksums / version): not probed.
- Peer-drop timeout for longer silences than 20 s; behaviour with more than one
  bot or with a GUI player alongside; desync handling of a real client when a bot
  is present (it should not matter, the bot's actions are simulated by everyone).
- Achievements: no console command reached the server (stdin closed, logs
  pristine), but the save's achievement state was not inspected.

## 9. What the LAN bot added (live/LAN.md, live/LAN_VERBS.md)

- Skipped ticks: the real client answers `SkippedTickClosure(s)` with the confirm
  `max(s + latency, next tick to send)` (decompiled `ClientMultiplayerManager::receiveSkippedTickClosure`).
  Naming our own horizon works for ordinary stalls but, after repeated long stalls, can run
  into a **skip storm**: the server skips every tick, the client confirms every skip and never
  sends a closure, and the server drops it ("peer dropped", reason 1). `NetClient` ends the
  session on a storm and `NetSession` joins again. [CAPTURE live, three drops]
- A client that left or was dropped keeps its character; joining again with the same name
  gives the same character and inventory (new peer id, `PlayerJoinGame` mode `connect`). [CAPTURE live]
- `NetClient.schedule(tick, ...)` puts an action in a chosen closure; Start/Stop walking `n`
  ticks apart moves the character exactly `n × 38/256` tiles. [CAPTURE live]
- Selection: the bot sends `SelectedEntityChanged` (87, exact position); the real client only
  sends the relative variants. Both select the entity under the position; a tree's selection box
  can win over a neighbouring building (live/LAN_VERBS.md traps).

### 9.1 Fragmented server heartbeats (the M5 stall, 2026-12-15)

- **What** [CAPTURE live, `tests/fixtures/netcap-fragmented-heartbeat.fcap`]: a server-to-client
  heartbeat whose tick closure carries many actions does not fit one datagram. With 72 input
  actions in one closure (our own `SelectedEntityChanged` / `DropItem`, echoed back by the server)
  it arrives as two datagrams of type 7 with the `fragmented` bit: fragment 0 (508 bytes, not
  last) and fragment 1 (250 bytes, last), same message id, `fragment_id` 0 and 1. Their bodies
  concatenated are exactly one heartbeat body (sequence 4301, closure tick 4295, 73 actions).
- **Why it stalled the client**: the datagram decoder kept fragments as raw bytes and the client
  ignored them. The heartbeat never arrived, so the client's next expected server sequence stayed
  there, it asked for it again in every heartbeat (`requests`), and the server's reply is the same
  oversized heartbeat again. Once the server had moved about 1270 heartbeats past it, its history no
  longer held it: server log `peer(1) wants a heartbeat(N) that we don't have` every tick, then
  `Disconnect notification for peer (1)`. Old client, live: tick frozen, 1278 heartbeats pending, drop
  within about 80 s. [CAPTURE live, runs r17-m5 / r18-m5 server logs and a lab reproduction]
- **Trigger in the plan**: `m5-0701-insert`, 72 copper cable into an assembler, which the executor
  does as 72 `DropItem` actions in one closure.
- **Fix**: `netproto.Reassembler` joins fragments by message id (any order, repeats ignored,
  incomplete messages forgotten after 64); `NetClient` feeds every datagram through it. After the
  fix the same 72 actions give one reassembled message and the tick keeps running at 60 per second.
- Whether the server expects a confirm for a fragmented heartbeat is not known; none is sent and
  none was needed. [CAPTURE live]

### 9.2 A dead session

The server drops a peer silently as far as the client can tell (its disconnect heartbeat may be
one of the undecodable ones). The client now ends the session when the newest server tick has not
moved for 10 s (`NetClient.dead_after`); `NetSession.ensure` joins again. The same `CheckCRCHeuristic`
actions that the client ignores are logged by the LAN runner as `crc.bin`: (u64 tick, u32 crc) per
server tick, a state hash to compare two runs of one plan. [CAPTURE: every tick carries one, 4035 in
a 67 s session, section 0.1]
