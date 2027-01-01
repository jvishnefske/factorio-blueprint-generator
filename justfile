# Local CI runner mirroring all non-secret GitHub Actions jobs
# (.github/workflows/ci.yml and .github/workflows/fuzz.yml).
# Hosted SonarCloud analysis (`sonar` job, requires SONAR_TOKEN) is separate.

set shell := ["bash", "-euo", "pipefail", "-c"]

venv_test := ".ci-venvs/test"
venv_torch := ".ci-venvs/az-torch"
venv_fuzz := ".ci-venvs/fuzz"

# Run all non-secret CI jobs (lint, tests+95%, az-torch+97%, broad 83.16% coverage, 60s fuzz, slow-sim).
ci:
    @just --justfile "{{justfile()}}" _run-in-env _ci

# Sync non-torch locked env, assert no torch, and run ruff format + lint checks.
ci-lint:
    @just --justfile "{{justfile()}}" _run-in-env _ci-lint

# Run non-torch fast non-game tests and enforce the 95% scoped gate + Sonar XML.
ci-test:
    @just --justfile "{{justfile()}}" _run-in-env _ci-test

# Run isolated az-torch tests and enforce the 97% scoped gate + Sonar XML.
ci-az-torch:
    @just --justfile "{{justfile()}}" _run-in-env _ci-az-torch

# Combine non-torch and az-torch coverage data, verify combine, and enforce 83.16% broad floor.
ci-full-coverage:
    @just --justfile "{{justfile()}}" _run-in-env _ci-full-coverage

# Run all 5 atheris fuzz targets in the isolated Python 3.12 fuzz env (default 60s each).
ci-fuzz seconds="60":
    @just --justfile "{{justfile()}}" _run-in-env _ci-fuzz "{{seconds}}"

# Run all 4 slow-sim shards (`m8`, `m10`, `lp`, `rest`) in the non-torch env.
ci-slow:
    @just --justfile "{{justfile()}}" _run-in-env _ci-slow

# On NixOS hosts using stub-ld (without nix-ld), supply native Nix Python 3.13/3.12,
# libstdc++/zlib, glibc ld-linux (for the locked ruff wheel), ffmpeg, and setfacl
# without user namespaces so host directory ownership checks remain intact.
# On standard Linux / Ubuntu CI / macOS this runs uv directly with zero nix calls.
[private]
_run-in-env +ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    unset LD_LIBRARY_PATH PYTHONPATH
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
    export FBG_CI_PY313="3.13"
    export FBG_CI_PY312="3.12"
    export FBG_CI_GLIBC_LD=""
    if [ -L /lib64/ld-linux-x86-64.so.2 ] && readlink /lib64/ld-linux-x86-64.so.2 | grep -q stub-ld; then
      if ! command -v nix >/dev/null 2>&1; then
        echo "ERROR: stub-ld detected without nix; cannot execute locked uv manylinux wheels." >&2
        exit 1
      fi
      root="{{justfile_directory()}}"
      env_file=$(nix build --no-link --print-out-paths --impure --expr "
        let
          flake = builtins.getFlake \"path:${root}\";
          pkgs = flake.inputs.nixpkgs.legacyPackages.\${builtins.currentSystem};
        in pkgs.writeText \"fbg-ci-nix-env.sh\" ''
          export FBG_CI_PY313=\"\${pkgs.python313}/bin/python3.13\"
          export FBG_CI_PY312=\"\${pkgs.python312}/bin/python3.12\"
          export FBG_CI_GLIBC_LD=\"\${pkgs.glibc}/lib/ld-linux-x86-64.so.2\"
          export LD_LIBRARY_PATH=\"\${pkgs.stdenv.cc.cc.lib}/lib:\${pkgs.zlib}/lib\"
          export PATH=\"\${pkgs.ffmpeg-full}/bin:\${pkgs.acl}/bin:\$PATH\"
          export UV_PYTHON_PREFERENCE=\"only-system\"
        ''
      ")
      # shellcheck disable=SC1090
      source "$env_file"
    fi
    exec just --justfile "{{justfile()}}" --working-directory "{{justfile_directory()}}" {{ARGS}}

[private]
_sync-test:
    UV_PROJECT_ENVIRONMENT="{{venv_test}}" uv sync --locked --python "${FBG_CI_PY313:-3.13}" \
      --no-build --no-install-project \
      --extra lp --extra rx --extra plot --extra az --group dev
    UV_PROJECT_ENVIRONMENT="{{venv_test}}" uv run --no-sync python -c \
      'import importlib.util; assert importlib.util.find_spec("torch") is None'

[private]
_sync-torch:
    UV_PROJECT_ENVIRONMENT="{{venv_torch}}" uv sync --locked --python "${FBG_CI_PY313:-3.13}" \
      --no-build --no-install-project \
      --extra lp --extra az --group dev --group az-torch

[private]
_sync-fuzz:
    UV_PROJECT_ENVIRONMENT="{{venv_fuzz}}" uv sync --locked --python "${FBG_CI_PY312:-3.12}" \
      --no-build --no-install-project \
      --group fuzz

[private]
_ci: _ci-lint _ci-test _ci-az-torch _ci-full-coverage (_ci-fuzz "60") _ci-slow

[private]
_ci-lint: _sync-test
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "${FBG_CI_GLIBC_LD:-}" ]; then
      "$FBG_CI_GLIBC_LD" "{{venv_test}}/bin/ruff" format --check .
      "$FBG_CI_GLIBC_LD" "{{venv_test}}/bin/ruff" check .
    else
      UV_PROJECT_ENVIRONMENT="{{venv_test}}" uv run --no-sync ruff format --check .
      UV_PROJECT_ENVIRONMENT="{{venv_test}}" uv run --no-sync ruff check .
    fi

[private]
_ci-test: _sync-test
    rm -f covdata-test.coverage coverage.xml
    COVERAGE_FILE=covdata-test.coverage UV_PROJECT_ENVIRONMENT="{{venv_test}}" \
      uv run --no-sync pytest -m "not game and not slow" \
      --cov=. --cov-fail-under=0 --cov-report= -q
    UV_PROJECT_ENVIRONMENT="{{venv_test}}" uv run --no-sync python tools/ci_coverage.py scoped \
      --data-file covdata-test.coverage \
      --from-pyproject pyproject.toml \
      --fail-under 95 \
      --xml coverage.xml

[private]
_ci-az-torch: _sync-torch
    rm -f covdata-az-torch.coverage coverage-az.xml
    COVERAGE_FILE=covdata-az-torch.coverage UV_PROJECT_ENVIRONMENT="{{venv_torch}}" \
      uv run --no-sync pytest \
      tests/test_az_model.py tests/test_az_train.py \
      tests/test_az_loop.py tests/test_azinfer.py \
      tests/test_az_real_learn.py tests/test_az_real_loop.py \
      tests/test_az_traces_train.py -q \
      --cov=. --cov-fail-under=0 --cov-report=
    UV_PROJECT_ENVIRONMENT="{{venv_torch}}" uv run --no-sync python tools/ci_coverage.py scoped \
      --data-file covdata-az-torch.coverage \
      --module az.model --module az.train --module az.loop \
      --module az.bench_infer --module az.real.learn \
      --module az.real.loop --module az.traces.train \
      --fail-under 97 \
      --xml coverage-az.xml

[private]
_ci-full-coverage: _sync-test
    UV_PROJECT_ENVIRONMENT="{{venv_test}}" uv run --no-sync python tools/ci_coverage.py full \
      --inputs covdata-test.coverage covdata-az-torch.coverage \
      --combined covdata-full.coverage \
      --fail-under 83.16

[private]
_ci-fuzz seconds="60": _sync-fuzz
    #!/usr/bin/env bash
    set -euo pipefail
    secs="{{seconds}}"
    case "$secs" in
      ''|*[!0-9]*) echo "ERROR: seconds must be a positive integer (got '$secs')" >&2; exit 1 ;;
    esac
    if (( 10#$secs <= 0 )); then
      echo "ERROR: seconds must be a positive integer (got '$secs')" >&2
      exit 1
    fi
    for target in elfsym maps blueprint energy extract; do
      echo "=== fuzz ($target, ${secs}s) ==="
      mkdir -p "fuzz/work/$target" fuzz/artifacts
      UV_PROJECT_ENVIRONMENT="{{venv_fuzz}}" uv run --no-sync python "fuzz/fuzz_${target}.py" \
        -max_total_time="$secs" -timeout=25 -rss_limit_mb=2048 \
        -artifact_prefix="fuzz/artifacts/${target}-" \
        "fuzz/work/$target" "fuzz/corpus/$target"
    done

[private]
_ci-slow: _sync-test
    #!/usr/bin/env bash
    set -euo pipefail
    logdir=$(mktemp -d "{{venv_test}}/.slow-logs.XXXXXX")
    declare -a shards=(m8 m10 lp rest)
    declare -A pids=()
    cleanup() {
      for pid in ${pids[@]+"${pids[@]}"}; do
        kill "$pid" 2>/dev/null || true
      done
      rm -rf "$logdir"
    }
    trap cleanup EXIT

    run_shard() {
      local shard="$1"
      shift
      UV_PROJECT_ENVIRONMENT="{{venv_test}}" uv run --no-sync pytest \
        -p no:cacheprovider -m "slow and not game" -q --durations=0 "$@" \
        > "$logdir/$shard.log" 2>&1
    }

    run_shard m8 tests/test_speedrun_sim.py::test_m8_reaches_blue_science_at_rate &
    pids[m8]=$!
    run_shard m10 tests/test_speedrun_sim.py::test_m10_launches_a_rocket &
    pids[m10]=$!
    run_shard lp tests/test_speedrun_sim.py::test_the_lp_build_order_launches_a_rocket_sooner_than_the_default &
    pids[lp]=$!
    run_shard rest \
      --deselect tests/test_speedrun_sim.py::test_m8_reaches_blue_science_at_rate \
      --deselect tests/test_speedrun_sim.py::test_m10_launches_a_rocket \
      --deselect tests/test_speedrun_sim.py::test_the_lp_build_order_launches_a_rocket_sooner_than_the_default &
    pids[rest]=$!

    rc=0
    for shard in "${shards[@]}"; do
      shard_rc=0
      wait "${pids[$shard]}" || shard_rc=$?
      echo "=== slow-sim ($shard) rc=$shard_rc ==="
      cat "$logdir/$shard.log"
      if [ "$shard_rc" -ne 0 ]; then
        rc="$shard_rc"
      fi
    done
    exit "$rc"
