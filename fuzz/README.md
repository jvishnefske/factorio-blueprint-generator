# Fuzzing

Coverage-guided fuzzing with [atheris](https://github.com/google/atheris) (libFuzzer for Python).

| Target | Entry points | Oracles |
| --- | --- | --- |
| `elfsym` | `live.elfsym.SymTab.from_file`, `min_load_vaddr` on arbitrary bytes | only `ElfError`; parsed symbols are consistent across `lookup`/`search`/`addr_to_sym` |
| `maps` | `live.elfsym.load_base` on arbitrary `/proc/<pid>/maps` text | never raises |
| `blueprint` | `factorio_bot.blueprint.decode` / `encode`, `live.bpimport.blueprint_entities` | only `ValueError`; `decode` returns a dict that round-trips through `encode`; decompression is bounded (`MAX_JSON_BYTES`) |
| `energy` | `factorio_bot.solver.parse_energy`, `tools/extract.py` `_watts` / `_joules` | only `ValueError`; results are finite |
| `extract` | `tools/extract.py` `extract()` on arbitrary JSON | only `ValueError` (`ExtractError` for a mis-shaped dump) |

`blueprint` input: byte 0 even means the rest is a blueprint string as typed; odd means the rest is the JSON
payload, which the harness wraps as `"0" + base64(zlib(...))` so mutations reach the JSON handling.

## Run locally

```sh
make fuzz                        # every target, FUZZ_SECONDS=60 each (uv run --with atheris)
uv run --with atheris==3.1.0 python fuzz/fuzz_elfsym.py <crash-file>   # reproduce
```

`fuzz/work/<target>/` collects new inputs (git-ignored); `fuzz/corpus/<target>/` holds the checked-in seeds
(the crafted ELF and maps text from `tests/test_elfsym.py`, a planner blueprint string, the
`tests/test_extract.py` dump plus a larger synthetic one).

## CI

`.github/workflows/fuzz.yml` runs every target for 60 s on pull requests and pushes to `main`, for 10 minutes
on the daily schedule, and for a chosen number of seconds via `workflow_dispatch`. The generated corpus is
carried between runs with `actions/cache`; crashing inputs are uploaded as artifacts. The harnesses live
outside the coverage-measured packages, so the 92% floor is unaffected.
