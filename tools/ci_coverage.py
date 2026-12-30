"""CI and local coverage verification helper.

Provides two subcommands shared between `.github/workflows/ci.yml` and `just ci`:

- `scoped`: enforce a module-scoped floor (e.g. 95% from pyproject.toml or 97%
  for the az-torch modules) and optionally emit Cobertura XML for SonarCloud
  from a full-tree `.coverage` data file.
- `full`: combine coverage data files from isolated runs (e.g. non-torch and
  az-torch), verify that every input file and covered line survived combine,
  and enforce the broad production Python coverage floor across the full
  audited scope (excluding only tests and vendored code; including tools/ and
  fuzz/).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import subprocess
import sys
import tomllib
from collections.abc import Sequence

import coverage

EXCLUDED_DIRS = frozenset({"tests", "test", "vendor", "vendored", "third_party"})
DEFAULT_FULL_FLOOR = 83.16


def _normalize_rel(path: str, root: pathlib.Path) -> str:
    p = pathlib.Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    return pathlib.PurePosixPath(path.replace("\\", "/")).as_posix()


def _load_coverage(data_file: pathlib.Path) -> coverage.Coverage:
    if not data_file.is_file() or data_file.stat().st_size == 0:
        raise RuntimeError(f"missing or empty coverage data file: {data_file}")
    cov = coverage.Coverage(config_file=False, data_file=str(data_file))
    cov.config.relative_files = True
    cov.load()
    if not cov.get_data().measured_files():
        raise RuntimeError(f"coverage data file has no measured files: {data_file}")
    return cov


def expand_modules(modules: Sequence[str], root: pathlib.Path) -> list[str]:
    """Expand dotted Python module/package names into repo-relative `.py` paths."""
    files: list[str] = []
    seen: set[str] = set()
    for mod in modules:
        rel = mod.replace(".", "/")
        mod_file = root / f"{rel}.py"
        pkg_dir = root / rel
        if mod_file.is_file():
            candidates = [f"{rel}.py"]
        elif pkg_dir.is_dir():
            candidates = sorted(p.relative_to(root).as_posix() for p in pkg_dir.rglob("*.py"))
        else:
            raise RuntimeError(f"configured coverage source does not exist: {mod}")
        if not candidates:
            raise RuntimeError(f"configured coverage package has no Python files: {mod}")
        for item in candidates:
            if item not in seen:
                seen.add(item)
                files.append(item)
    if not files:
        raise RuntimeError("no coverage source files resolved")
    return files


def load_pyproject_modules(pyproject_path: pathlib.Path) -> list[str]:
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    sources = data.get("tool", {}).get("coverage", {}).get("run", {}).get("source", [])
    if not isinstance(sources, list) or not sources:
        raise RuntimeError(f"no [tool.coverage.run].source entries in {pyproject_path}")
    return [str(s) for s in sources]


def _git_ls(root: pathlib.Path, args: Sequence[str]) -> list[str]:
    out = subprocess.check_output(["git", "ls-files", *args, "-z"], cwd=root)
    return [name for name in out.decode("utf-8").split("\0") if name]


def audited_production_files(root: pathlib.Path) -> list[str]:
    """Return full audited production Python scope (exclude only tests/vendor)."""
    names = _git_ls(root, ["-co", "--exclude-standard"])
    deleted = set(_git_ls(root, ["-d"]))
    files: list[str] = []
    for name in sorted(set(names) - deleted):
        if not name.endswith(".py"):
            continue
        posix = pathlib.PurePosixPath(name)
        if any(part in EXCLUDED_DIRS for part in posix.parts):
            continue
        if posix.name.startswith("test_") or posix.name == "conftest.py":
            continue
        files.append(name)
    return files


def analyze_files(
    cov: coverage.Coverage,
    root: pathlib.Path,
    files: Sequence[str],
    *,
    include_excluded: bool = False,
) -> dict:
    """Compute exact per-file and total statement coverage via `cov.analysis2`."""
    if include_excluded:
        reporter = coverage.Coverage(config_file=False, data_file=cov.config.data_file)
        reporter.config.relative_files = True
        reporter.set_option("report:exclude_lines", [])
        reporter.load()
        cov = reporter
    results: dict[str, dict] = {}
    errors: dict[str, str] = {}
    totals: dict[str, int | float | None] = {"statements": 0, "covered": 0, "missing": 0}
    for name in files:
        try:
            _, stmts, _, missing, _ = cov.analysis2(str(root / name))
        except Exception as exc:
            errors[name] = repr(exc)
            continue
        stmt_count = len(stmts)
        miss_count = len(missing)
        cov_count = stmt_count - miss_count
        results[name] = {
            "statements": stmt_count,
            "covered": cov_count,
            "missing": miss_count,
            "missing_lines": list(missing),
        }
        totals["statements"] = int(totals["statements"] or 0) + stmt_count
        totals["covered"] = int(totals["covered"] or 0) + cov_count
        totals["missing"] = int(totals["missing"] or 0) + miss_count
    stmts_total = int(totals["statements"] or 0)
    cov_total = int(totals["covered"] or 0)
    totals["percent"] = 100.0 * cov_total / stmts_total if stmts_total else None
    return {"files": results, "errors": errors, "totals": totals}


def combine_and_verify(
    inputs: Sequence[pathlib.Path],
    combined_path: pathlib.Path,
    root: pathlib.Path,
) -> tuple[coverage.Coverage, dict[str, int]]:
    """Combine coverage files and verify no input file or covered line was lost."""
    if not inputs:
        raise RuntimeError("at least one input coverage file is required")

    resolved_inputs = [p.resolve() for p in inputs]
    resolved_combined = combined_path.resolve()

    for inp in resolved_inputs:
        if inp == resolved_combined or (
            inp.exists() and resolved_combined.exists() and inp.samefile(resolved_combined)
        ):
            raise RuntimeError(f"combined output aliases input coverage file: {inp}")

    with contextlib.chdir(root):
        expected_lines: dict[str, set[int]] = {}
        per_input_files: dict[str, int] = {}
        for orig, inp in zip(inputs, resolved_inputs, strict=True):
            cov_in = _load_coverage(inp)
            data_in = cov_in.get_data()
            measured = sorted(data_in.measured_files())
            input_line_count = 0
            for raw_file in measured:
                lines = set(data_in.lines(raw_file) or ())
                input_line_count += len(lines)
                rel = _normalize_rel(raw_file, root)
                expected_lines.setdefault(rel, set()).update(lines)
            if input_line_count == 0:
                raise RuntimeError(f"coverage data file has zero covered lines: {orig}")
            per_input_files[str(orig)] = len(measured)

        if resolved_combined.exists():
            resolved_combined.unlink()
        resolved_combined.parent.mkdir(parents=True, exist_ok=True)

        combiner = coverage.Coverage(config_file=False, data_file=str(resolved_combined))
        combiner.config.relative_files = True
        combiner.combine(data_paths=[str(p) for p in resolved_inputs], strict=True, keep=True)
        combiner.save()

        verified = _load_coverage(resolved_combined)
        combined_data = verified.get_data()
        actual_lines: dict[str, set[int]] = {}
        for raw_file in combined_data.measured_files():
            rel = _normalize_rel(raw_file, root)
            actual_lines.setdefault(rel, set()).update(combined_data.lines(raw_file) or ())

    missing_files = sorted(set(expected_lines) - set(actual_lines))
    if missing_files:
        raise RuntimeError(
            f"coverage combine lost {len(missing_files)} measured file(s): {missing_files[:5]}"
        )
    for rel, lines in sorted(expected_lines.items()):
        lost = lines - actual_lines[rel]
        if lost:
            raise RuntimeError(
                f"coverage combine lost {len(lost)} line(s) in {rel}: {sorted(lost)[:10]}"
            )

    return verified, per_input_files


def cmd_scoped(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.root).resolve()
    data_file = pathlib.Path(args.data_file).resolve()
    xml_path = pathlib.Path(args.xml).resolve() if args.xml else None
    pyproject_path = (root / args.from_pyproject).resolve() if args.from_pyproject else None

    modules: list[str] = []
    if pyproject_path is not None:
        modules.extend(load_pyproject_modules(pyproject_path))
    if args.module:
        modules.extend(args.module)
    if not modules:
        raise RuntimeError("specify --from-pyproject and/or at least one --module")

    files = expand_modules(modules, root)
    with contextlib.chdir(root):
        cov = _load_coverage(data_file)
        cov.report(morfs=files, show_missing=True)
        if xml_path is not None:
            xml_path.parent.mkdir(parents=True, exist_ok=True)
            cov.xml_report(morfs=files, outfile=str(xml_path))
        summary = analyze_files(cov, root, files)

    if summary["errors"]:
        raise RuntimeError(f"coverage analysis errors: {summary['errors']}")
    totals = summary["totals"]
    pct = totals["percent"]
    if pct is None:
        raise RuntimeError("scoped coverage analyzed zero statements")

    print(
        f"Scoped coverage: {totals['covered']}/{totals['statements']} statements "
        f"({pct:.2f}%), floor: {args.fail_under:.2f}%"
    )
    if pct < args.fail_under:
        print(
            f"FAIL: scoped coverage {pct:.4f}% is below floor {args.fail_under:.2f}%",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_full(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.root).resolve()
    inputs = [pathlib.Path(p) for p in args.inputs]
    combined_path = pathlib.Path(args.combined)
    json_out = pathlib.Path(args.json_out).resolve() if args.json_out else None

    cov, per_input_files = combine_and_verify(inputs, combined_path, root)
    files = audited_production_files(root)
    if not files:
        raise RuntimeError("audited production Python file scope is empty")

    with contextlib.chdir(root):
        summary = analyze_files(cov, root, files, include_excluded=True)

    if summary["errors"]:
        raise RuntimeError(f"coverage analysis errors: {summary['errors']}")
    totals = summary["totals"]
    pct = totals["percent"]
    if pct is None:
        raise RuntimeError("full coverage analyzed zero statements")

    result = {
        "scope": (
            "git tracked and untracked non-ignored Python; exclude test directories, "
            "test_*.py, conftest.py, vendor/vendored/third_party directories"
        ),
        "inputs": per_input_files,
        "file_count": len(files),
        "measured_count": len(cov.get_data().measured_files()),
        "totals": totals,
        "errors": summary["errors"],
        "files": summary["files"],
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"Combined {len(inputs)} coverage file(s) -> {combined_path} "
        f"(verified {result['measured_count']} measured files)"
    )
    for inp, count in per_input_files.items():
        print(f"  input {inp}: {count} measured files")
    print(
        f"Full production Python coverage ({len(files)} files): "
        f"{totals['covered']}/{totals['statements']} statements "
        f"({pct:.4f}%), floor: {args.fail_under:.2f}%"
    )
    if pct < args.fail_under:
        worst = sorted(
            summary["files"].items(),
            key=lambda kv: (-kv[1]["missing"], kv[0]),
        )[:15]
        print(
            f"FAIL: full coverage {pct:.4f}% is below floor {args.fail_under:.2f}%",
            file=sys.stderr,
        )
        print("Largest missing-statement files:", file=sys.stderr)
        for name, entry in worst:
            if entry["missing"] > 0:
                print(
                    f"  {name}: {entry['covered']}/{entry['statements']} "
                    f"({entry['missing']} missing)",
                    file=sys.stderr,
                )
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CI and local coverage verification helper.")
    parser.add_argument("--root", default=".", help="Repository root directory (default: .)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scoped = sub.add_parser("scoped", help="Enforce scoped coverage floor and emit XML.")
    p_scoped.add_argument("--data-file", required=True, help="Input .coverage data file")
    p_scoped.add_argument("--from-pyproject", help="Read [tool.coverage.run].source from TOML")
    p_scoped.add_argument(
        "--module", action="append", default=[], help="Dotted module/package name (repeatable)"
    )
    p_scoped.add_argument("--fail-under", type=float, required=True, help="Coverage floor percent")
    p_scoped.add_argument("--xml", help="Optional Cobertura XML output path")
    p_scoped.set_defaults(func=cmd_scoped)

    p_full = sub.add_parser("full", help="Combine coverage files and enforce broad floor.")
    p_full.add_argument(
        "--inputs", nargs="+", required=True, help="Input .coverage data files to combine"
    )
    p_full.add_argument("--combined", required=True, help="Combined output .coverage path")
    p_full.add_argument(
        "--fail-under",
        type=float,
        default=DEFAULT_FULL_FLOOR,
        help=f"Broad coverage floor percent (default: {DEFAULT_FULL_FLOOR})",
    )
    p_full.add_argument("--json-out", help="Optional JSON summary output path")
    p_full.set_defaults(func=cmd_full)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
