"""Tests for tools/ci_coverage.py (scoped and full broad coverage enforcement)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import xml.etree.ElementTree as ET

import coverage
import pytest

from tools import ci_coverage


def _init_git_repo(root: pathlib.Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=root, check=True)


def _write_cov_file(
    data_file: pathlib.Path,
    lines_by_file: dict[str, list[int]],
    root: pathlib.Path,
) -> None:
    import contextlib

    with contextlib.chdir(root):
        cov = coverage.Coverage(config_file=False, data_file=str(data_file))
        cov.config.relative_files = True
        data = cov.get_data()
        data.add_lines(dict(lines_by_file))
        cov.save()


def test_audited_production_files_includes_tools_and_fuzz_and_excludes_only_tests_and_vendor(
    tmp_path: pathlib.Path,
):
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text(".ci-venvs/\nignored.py\n", encoding="utf-8")

    files = [
        "main.py",
        "pkg/mod.py",
        "tools/helper.py",
        "fuzz/fuzz_target.py",
        "verify/run.py",
        "tests/test_mod.py",
        "test/helper.py",
        "vendor/lib.py",
        "vendored/lib.py",
        "third_party/lib.py",
        "test_root.py",
        "conftest.py",
        "pkg/conftest.py",
        "ignored.py",
        ".ci-venvs/env/lib.py",
        "README.md",
    ]
    for rel in files:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x = 1\n", encoding="utf-8")

    subprocess.run(
        ["git", "add", "main.py", "pkg/mod.py", "tools/helper.py"], cwd=tmp_path, check=True
    )
    # Tracked then deleted file must not be included
    deleted = tmp_path / "gone.py"
    deleted.write_text("y = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "gone.py"], cwd=tmp_path, check=True)
    deleted.unlink()

    got = ci_coverage.audited_production_files(tmp_path)
    assert got == [
        "fuzz/fuzz_target.py",
        "main.py",
        "pkg/mod.py",
        "tools/helper.py",
        "verify/run.py",
    ]


def test_expand_modules_handles_files_packages_duplicates_and_errors(tmp_path: pathlib.Path):
    (tmp_path / "alpha.py").write_text("a = 1\n", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "sub.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "empty_pkg").mkdir()

    assert ci_coverage.expand_modules(["alpha", "pkg", "alpha"], tmp_path) == [
        "alpha.py",
        "pkg/__init__.py",
        "pkg/sub.py",
    ]

    with pytest.raises(RuntimeError, match="does not exist"):
        ci_coverage.expand_modules(["missing_mod"], tmp_path)

    with pytest.raises(RuntimeError, match="no Python files"):
        ci_coverage.expand_modules(["empty_pkg"], tmp_path)

    with pytest.raises(RuntimeError, match="no coverage source files"):
        ci_coverage.expand_modules([], tmp_path)


def test_load_pyproject_modules_reads_and_validates(tmp_path: pathlib.Path):
    pp = tmp_path / "pyproject.toml"
    pp.write_text('[tool.coverage.run]\nsource = ["a.b", "c"]\n', encoding="utf-8")
    assert ci_coverage.load_pyproject_modules(pp) == ["a.b", "c"]

    empty_pp = tmp_path / "empty.toml"
    empty_pp.write_text("[project]\nname = 'x'\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no \\[tool.coverage.run\\].source"):
        ci_coverage.load_pyproject_modules(empty_pp)


def test_scoped_enforces_floor_and_writes_cobertura_xml(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    (tmp_path / "pkg" / "b.py").write_text("z = 3\nw = 4\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[tool.coverage.run]\nsource = ["pkg.a"]\n', encoding="utf-8"
    )

    data_file = tmp_path / "covdata-test.coverage"
    _write_cov_file(data_file, {"pkg/a.py": [1, 2], "pkg/b.py": [1]}, tmp_path)
    xml_out = tmp_path / "out" / "coverage.xml"

    rc = ci_coverage.main(
        [
            "--root",
            str(tmp_path),
            "scoped",
            "--data-file",
            str(data_file),
            "--from-pyproject",
            "pyproject.toml",
            "--fail-under",
            "95",
            "--xml",
            str(xml_out),
        ]
    )
    assert rc == 0
    assert xml_out.is_file()
    tree = ET.parse(xml_out)
    classes = [el.attrib["filename"] for el in tree.findall(".//class")]
    assert classes == ["pkg/a.py"]

    # Failing floor on pkg.b (50% < 97%)
    rc_fail = ci_coverage.main(
        [
            "--root",
            str(tmp_path),
            "scoped",
            "--data-file",
            str(data_file),
            "--module",
            "pkg.b",
            "--fail-under",
            "97",
        ]
    )
    assert rc_fail == 1
    assert "FAIL: scoped coverage" in capsys.readouterr().err


def test_scoped_error_paths(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    (tmp_path / "empty.py").write_text("# comment only\n", encoding="utf-8")
    data_file = tmp_path / "cov.data"
    _write_cov_file(data_file, {"empty.py": [1]}, tmp_path)

    # No --from-pyproject and no --module
    rc = ci_coverage.main(
        ["--root", str(tmp_path), "scoped", "--data-file", str(data_file), "--fail-under", "50"]
    )
    assert rc == 1
    assert "specify --from-pyproject" in capsys.readouterr().err

    # Zero statements
    rc_zero = ci_coverage.main(
        [
            "--root",
            str(tmp_path),
            "scoped",
            "--data-file",
            str(data_file),
            "--module",
            "empty",
            "--fail-under",
            "50",
        ]
    )
    assert rc_zero == 1
    assert "zero statements" in capsys.readouterr().err


def test_full_combines_verifies_and_enforces_floor(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
):
    _init_git_repo(tmp_path)
    (tmp_path / "app.py").write_text("a = 1\nb = 2\nc = 3\nd = 4\n", encoding="utf-8")
    (tmp_path / "torch_mod.py").write_text("t1 = 1\nt2 = 2\n", encoding="utf-8")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "cli.py").write_text("u = 1\nv = 2\n", encoding="utf-8")
    (tmp_path / "fuzz").mkdir()
    (tmp_path / "fuzz" / "fuzz_x.py").write_text("f = 1\ng = 2\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("assert True\n", encoding="utf-8")

    nt_cov = tmp_path / "covdata-test.coverage"
    t_cov = tmp_path / "covdata-az-torch.coverage"
    combined = tmp_path / "covdata-full.coverage"
    json_out = tmp_path / "out" / "full.json"

    # app: 4/4, tools/cli: 2/2, torch_mod: 2/2, fuzz/fuzz_x: 1/2 -> 9/10 = 90.0%
    _write_cov_file(nt_cov, {"app.py": [1, 2, 3, 4], "tools/cli.py": [1, 2]}, tmp_path)
    _write_cov_file(t_cov, {"torch_mod.py": [1, 2], "fuzz/fuzz_x.py": [1]}, tmp_path)
    # Pre-seed stale combined file to verify it is replaced cleanly
    combined.write_text("stale", encoding="utf-8")

    rc_pass = ci_coverage.main(
        [
            "--root",
            str(tmp_path),
            "full",
            "--inputs",
            str(nt_cov),
            str(t_cov),
            "--combined",
            str(combined),
            "--fail-under",
            "83.16",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc_pass == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["file_count"] == 4
    assert report["totals"]["statements"] == 10
    assert report["totals"]["covered"] == 9
    assert report["totals"]["percent"] == pytest.approx(90.0)
    assert nt_cov.is_file() and t_cov.is_file()

    # Exact floor boundary: 90.0% fails against 90.01%
    rc_fail = ci_coverage.main(
        [
            "--root",
            str(tmp_path),
            "full",
            "--inputs",
            str(nt_cov),
            str(t_cov),
            "--combined",
            str(combined),
            "--fail-under",
            "90.01",
        ]
    )
    assert rc_fail == 1
    err = capsys.readouterr().err
    assert "FAIL: full coverage 90.0000% is below floor 90.01%" in err
    assert "fuzz/fuzz_x.py" in err


def test_combine_and_verify_catches_missing_empty_and_corrupt_inputs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    with pytest.raises(RuntimeError, match="at least one input"):
        ci_coverage.combine_and_verify([], tmp_path / "c.cov", tmp_path)

    with pytest.raises(RuntimeError, match="missing or empty"):
        ci_coverage.combine_and_verify([tmp_path / "nope.cov"], tmp_path / "c.cov", tmp_path)

    empty_file = tmp_path / "empty.cov"
    empty_file.write_bytes(b"")
    with pytest.raises(RuntimeError, match="missing or empty"):
        ci_coverage.combine_and_verify([empty_file], tmp_path / "c.cov", tmp_path)

    # Valid sqlite coverage file with zero measured files
    no_files_cov = tmp_path / "nofiles.cov"
    empty_data = coverage.CoverageData(basename=str(no_files_cov))
    empty_data.add_lines({})
    empty_data.write()
    assert no_files_cov.stat().st_size > 0
    with pytest.raises(RuntimeError, match="no measured files"):
        ci_coverage.combine_and_verify([no_files_cov], tmp_path / "c.cov", tmp_path)

    # Measured file with zero lines
    zero_lines_cov = tmp_path / "zerolines.cov"
    _write_cov_file(zero_lines_cov, {"a.py": []}, tmp_path)
    with pytest.raises(RuntimeError, match="zero covered lines"):
        ci_coverage.combine_and_verify([zero_lines_cov], tmp_path / "c.cov", tmp_path)

    # Simulated combine losing a file
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("z = 3\n", encoding="utf-8")
    in1 = tmp_path / "in1.cov"
    in2 = tmp_path / "in2.cov"
    _write_cov_file(in1, {"a.py": [1, 2]}, tmp_path)
    _write_cov_file(in2, {"b.py": [1]}, tmp_path)

    def _drop_second_file(self, data_paths=None, strict=False, keep=False):
        self.get_data().add_lines({str(tmp_path / "a.py"): [1, 2]})

    monkeypatch.setattr(coverage.Coverage, "combine", _drop_second_file)
    with pytest.raises(RuntimeError, match="lost 1 measured file"):
        ci_coverage.combine_and_verify([in1, in2], tmp_path / "out.cov", tmp_path)

    # Simulated combine losing a covered line
    def _drop_one_line(self, data_paths=None, strict=False, keep=False):
        self.get_data().add_lines({str(tmp_path / "a.py"): [1], str(tmp_path / "b.py"): [1]})

    monkeypatch.setattr(coverage.Coverage, "combine", _drop_one_line)
    with pytest.raises(RuntimeError, match="lost 1 line"):
        ci_coverage.combine_and_verify([in1, in2], tmp_path / "out.cov", tmp_path)


def test_normalize_rel_and_analysis_errors(tmp_path: pathlib.Path):
    assert ci_coverage._normalize_rel("pkg\\mod.py", tmp_path) == "pkg/mod.py"
    assert ci_coverage._normalize_rel("/outside/elsewhere.py", tmp_path) == "/outside/elsewhere.py"

    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    data_file = tmp_path / "cov.data"
    _write_cov_file(data_file, {"broken.py": [1]}, tmp_path)
    cov = ci_coverage._load_coverage(data_file)
    summary = ci_coverage.analyze_files(cov, tmp_path, ["broken.py"])
    assert "broken.py" in summary["errors"]


def test_full_errors_on_empty_scope_or_syntax_error(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
):
    _init_git_repo(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_only.py").write_text("x = 1\n", encoding="utf-8")
    in1 = tmp_path / "in1.cov"
    _write_cov_file(in1, {"tests/test_only.py": [1]}, tmp_path)

    rc = ci_coverage.main(
        [
            "--root",
            str(tmp_path),
            "full",
            "--inputs",
            str(in1),
            "--combined",
            str(tmp_path / "c.cov"),
        ]
    )
    assert rc == 1
    assert "scope is empty" in capsys.readouterr().err

    # Add broken production file
    (tmp_path / "bad.py").write_text("def bad(:\n", encoding="utf-8")
    rc2 = ci_coverage.main(
        [
            "--root",
            str(tmp_path),
            "full",
            "--inputs",
            str(in1),
            "--combined",
            str(tmp_path / "c.cov"),
        ]
    )
    assert rc2 == 1
    assert "coverage analysis errors" in capsys.readouterr().err
