# Ghidra tooling for the Factorio binary

Nothing generated here is committed: the project, the decompiled text and the binary
stay under `~/.hermes/cache/scratch/ghidra-factorio/` (licensing). Only these
scripts and the name lists are in the repo. The protocol write-up built with them
is `live/PROTOCOL.md`.

Ghidra refuses project paths with a component that starts with a dot
(`.hermes`), so go through a symlink:

```sh
G=~/.hermes/cache/scratch/ghidra-factorio; ln -sfn $G /var/tmp/ghidra-factorio
L=/var/tmp/ghidra-factorio
BIN=/nix/store/abpw0vjyakaln493j027lqhjp5r3scwq-factorio-space-age-2.0.77/bin/.factorio-wrapped

# fast import without analysis (seconds): good enough for decompiling named functions
GHIDRA_HEADLESS_MAXMEM=8G ghidra-analyzeHeadless $L/proj_quick factorio_quick -import $BIN -noanalysis
# full auto-analysis (74 min here, ~9 GB RSS, 1.7 GB project; run in the background)
GHIDRA_HEADLESS_MAXMEM=14G ghidra-analyzeHeadless $L/proj_full factorio_full -import $BIN

# decompile a name list into text files (works on either project; read-only)
ghidra-analyzeHeadless $L/proj_quick factorio_quick -process .factorio-wrapped -readOnly -noanalysis \
    -scriptPath tools/ghidra -postScript DecompileNamed.java tools/ghidra/names_protocol.txt $L/decomp/quick1
python tools/ghidra/annotate_strings.py $BIN $L/decomp/quick1   # inline .L.str literals
```

- `DecompileNamed.java`: patterns are `=symbol` (exact), a substring, or `@0xaddr`.
  Ghidra places the PIE image at 0x100000, so Ghidra addresses are ELF symbol values
  + 0x100000. Functions are created on demand when the import had no analysis.
- `annotate_strings.py`: rewrites `_L_str_N` to `_L_str_N/*"text"*/` from the ELF
  symbol table.
- `enumstr.py`: recovers enum id → name tables by emulating `Enum::str()` under
  unicorn (not in the devshell:
  `nix-shell -p 'python3.withPackages (p: [p.unicorn])'`).
- `names_protocol*.txt`: the functions behind each claim in `live/PROTOCOL.md`.
