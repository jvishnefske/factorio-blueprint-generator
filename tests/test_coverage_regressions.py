import os

import coverage
import pytest

from tools import ci_coverage


def _write_cov_file(path, lines, root):
    cov = coverage.Coverage(config_file=False, data_file=str(path))
    cov.config.relative_files = True
    cov.get_data().add_lines({str(root / name): values for name, values in lines.items()})
    cov.save()


def test_full_counts_pragma_excluded_lines(tmp_path):
    source = tmp_path / "a.py"
    source.write_text("x = 1\nif x:  # pragma: no cover\n    y = 2\n")
    data = tmp_path / "in.cov"
    _write_cov_file(data, {"a.py": [1]}, tmp_path)
    cov = ci_coverage._load_coverage(data)
    summary = ci_coverage.analyze_files(cov, tmp_path, ["a.py"], include_excluded=True)
    assert summary["totals"]["statements"] == 3
    assert summary["totals"]["covered"] == 1
    assert summary["files"]["a.py"]["missing_lines"] == [2, 3]


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_combine_rejects_alias_without_deleting_input(tmp_path, alias):
    inp = tmp_path / "in.cov"
    _write_cov_file(inp, {"a.py": [1]}, tmp_path)
    before = inp.read_bytes()
    out = tmp_path / "out.cov"
    if alias == "same":
        out = inp
    elif alias == "symlink":
        out.symlink_to(inp)
    else:
        os.link(inp, out)
    with pytest.raises(RuntimeError, match="alias"):
        ci_coverage.combine_and_verify([inp], out, tmp_path)
    assert inp.read_bytes() == before
