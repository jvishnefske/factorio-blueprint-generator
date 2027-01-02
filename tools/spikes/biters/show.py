import json
import sys
from pathlib import Path

W = Path(__file__).parent / "results"
for f in sorted(W.glob("stake*.json")):
    for k, v in json.loads(f.read_text()).items():
        n = v["new_nests"] or 1
        h = v["new_by_chunk_distance_to_stake"]
        pct = {d: round(100 * c / n, 1) for d, c in h.items()}
        print(f.name, k, {a: b for a, b in v.items() if a != "new"}, "pct", pct)
for f in sorted(W.glob("pollute-*.json")):
    d = json.loads(f.read_text())
    print(f.name, "sites", d["sites"], "per_min", round(d["per_min"]), "setup", d.get("setup"))
    rows = d["rows"]
    step = max(1, len(rows) // 8) if len(sys.argv) < 2 else 1
    for i, r in enumerate(rows):
        if i % step == 0 or r is rows[-1]:
            kills = r.get("kills")
            print(
                "  ",
                r["game_min"],
                "min: spawners polluted",
                r["spawners_polluted"],
                "max",
                round(r["max_spawner_pollution"], 1),
                "built",
                r["built"],
                "lost",
                r["lost"],
                "turrets",
                r.get("turrets"),
                "t_lost",
                r.get("turrets_lost"),
                "ammo",
                r.get("ammo"),
                "kills",
                sum(kills.values()) if isinstance(kills, dict) else kills,
                "chunks",
                r["polluted_chunks"],
                "total",
                round(r["total_pollution"]),
                "evo",
                round(r["evolution"], 3),
            )
    if rows and isinstance(rows[-1].get("losses"), dict):
        print("   losses", rows[-1]["losses"], "kills", rows[-1].get("kills"))
