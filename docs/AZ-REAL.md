# AZ-REAL: AlphaZero-style learning against the REAL headless Factorio server

The owner's instruction: *"i don't trust the simulation; if you want alpha zero to be efficient
run self play against headless."* In this harness the truth is the real game: every number
that decides anything below (time to a milestone, research, promotion) was measured on a real
headless Factorio 2.0.77 server driven by the LAN protocol bot (`live/lan.py`,
`live/netexec.py`, `live/netverbs.py`). The macro-world of `docs/AZ.md` is used only as a
**search surrogate** that every real transition corrects; it is never the evaluator and never
a promotion gate.

PLACEHOLDER-RESULTS

## How to run each stage

```sh
export PATH=/run/current-system/sw/bin:$HOME/.nix-profile/bin:$PATH
# reactivex is not in the dev shell: uv pip install --target <dir> reactivex ; PYTHONPATH=<dir>
LAN=~/.hermes/cache/scratch/fbot-az-real/lan      # base/ (template save), map/, state-offsets.json

# the fast suite (no game)
nix develop -c python -m pytest -m "not game and not slow"

# R0: the compiler's mission, N times (one run per command; distinct ports each)
FBOT_LAN_ROOT=$LAN nix develop -c python -m live.lan run --through M3 --bind 127.0.0.1 \
  --port 36001 --oracle-port 36101 --workdir ROOT/run1 --fresh --checkpoints ROOT/ckpt
nix develop -c python -m az.real.measure r0 ROOT --out OUT

# R1: branching costs from a milestone save
nix develop -c python -m az.real.probe $LAN --save M3.zip --work W --out r1.csv

# one real episode (the pool's unit of work), pristine
nix develop -c python -m az.real.episode --workdir W --root $LAN --port 36001 \
  --oracle-port 36101 --reference
#   non-pristine fast mode adds:  --speed 8 --rcon-port 36201

# the whole learning loop (torch on the Vega through ROCm, workers numpy-only)
ROCM='python3.withPackages(p:[p.torchWithRocm p.numpy])'
nix-shell --impure -p "$ROCM" --run "PYTHONPATH=$PWD:<reactivex dir> \
  python -m az.real.loop --root ROOT --lan-root $LAN --iterations 6 --workers 4"
touch ROOT/STOP      # finish what is running, start nothing new
```
