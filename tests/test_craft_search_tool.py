"""Tests for tools/craft_search.py CLI path validation and table generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools import craft_search as tool  # noqa: E402

SAMPLE_DUMP = {
    "item-group": {"logistics": {"order": "a"}},
    "item-subgroup": {"inserter": {"group": "logistics", "order": "c"}},
    "item": {
        "burner-inserter": {"subgroup": "inserter", "order": "a[burner-inserter]"},
        "inserter": {"subgroup": "inserter", "order": "b[inserter]"},
    },
    "recipe": {
        "burner-inserter": {"results": [{"name": "burner-inserter", "amount": 1}]},
        "inserter": {"results": [{"name": "inserter", "amount": 1}]},
    },
}

SAMPLE_LOCALE = """
[item-name]
burner-inserter=Burner inserter
inserter=Inserter
"""


def _write_fixtures(root: Path) -> tuple[Path, Path]:
    dump = root / "data-raw-dump.json"
    dump.write_text(json.dumps(SAMPLE_DUMP), encoding="utf-8")
    locale = root / "base.cfg"
    locale.write_text(SAMPLE_LOCALE, encoding="utf-8")
    return dump, locale


def test_main_generates_table_from_json_and_cfg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    dump, locale = _write_fixtures(tmp_path)
    out = tmp_path / "out.json"

    rc = tool.main([str(dump), str(locale)], out_path=out)

    assert rc == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert set(written) == {"burner-inserter", "inserter"}
    assert written["inserter"]["name"] == "Inserter"
    assert written["inserter"]["group"] == "logistics"
    assert written["burner-inserter"]["name"] == "Burner inserter"


def test_main_accepts_lang_locale_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    dump, _ = _write_fixtures(tmp_path)
    lang = tmp_path / "en.lang"
    lang.write_text(SAMPLE_LOCALE, encoding="utf-8")
    out = tmp_path / "out.json"

    rc = tool.main([str(dump), str(lang)], out_path=out)

    assert rc == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["inserter"]["name"] == "Inserter"


def test_main_accepts_data_dir_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    dump, _ = _write_fixtures(tmp_path)
    cfg = tmp_path / "data" / "base" / "locale" / "en" / "base.cfg"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(SAMPLE_LOCALE, encoding="utf-8")
    out = tmp_path / "out.json"

    rc = tool.main([str(dump), "--data-dir", str(tmp_path / "data")], out_path=out)

    assert rc == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["inserter"]["name"] == "Inserter"


def test_refuses_dotdot_segments_in_dump_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    _, locale = _write_fixtures(tmp_path)
    traversal = sub / ".." / "data-raw-dump.json"

    with pytest.raises(SystemExit) as exc:
        tool.main([str(traversal), str(locale)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    assert ".." in capsys.readouterr().err


def test_refuses_dotdot_segments_in_locale_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    sub = tmp_path / "sub"
    sub.mkdir()
    dump, _ = _write_fixtures(tmp_path)
    traversal = sub / ".." / "base.cfg"

    with pytest.raises(SystemExit) as exc:
        tool.main([str(dump), str(traversal)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    assert ".." in capsys.readouterr().err


def test_refuses_directory_for_dump_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _, locale = _write_fixtures(tmp_path)
    subdir = tmp_path / "as-dir.json"
    subdir.mkdir()

    with pytest.raises(SystemExit) as exc:
        tool.main([str(subdir), str(locale)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    assert "directory" in capsys.readouterr().err


def test_refuses_directory_for_locale_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    dump, _ = _write_fixtures(tmp_path)
    subdir = tmp_path / "locale-dir"
    subdir.mkdir()

    with pytest.raises(SystemExit) as exc:
        tool.main([str(dump), str(subdir)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    assert "directory" in capsys.readouterr().err


def test_refuses_missing_dump_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _, locale = _write_fixtures(tmp_path)
    missing = tmp_path / "does-not-exist.json"

    with pytest.raises(SystemExit) as exc:
        tool.main([str(missing), str(locale)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_refuses_missing_locale_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    dump, _ = _write_fixtures(tmp_path)
    missing = tmp_path / "missing.cfg"

    with pytest.raises(SystemExit) as exc:
        tool.main([str(dump), str(missing)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_refuses_wrong_suffix_for_dump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    _, locale = _write_fixtures(tmp_path)
    wrong = tmp_path / "dump.txt"
    wrong.write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        tool.main([str(wrong), str(locale)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "suffix" in err
    assert ".json" in err


def test_refuses_wrong_suffix_for_locale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    dump, _ = _write_fixtures(tmp_path)
    wrong = tmp_path / "locale.txt"
    wrong.write_text(SAMPLE_LOCALE, encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        tool.main([str(dump), str(wrong)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "suffix" in err
    assert ".cfg" in err


def test_refuses_symlink_escaping_allowed_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(SAMPLE_DUMP), encoding="utf-8")
    monkeypatch.chdir(work)
    _, locale = _write_fixtures(work)
    escape = work / "link.json"
    escape.symlink_to(outside)

    with pytest.raises(SystemExit) as exc:
        tool.main([str(escape), str(locale)], out_path=work / "out.json")

    assert exc.value.code == 2
    assert "outside allowed roots" in capsys.readouterr().err


def test_refuses_missing_locale_and_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    dump, _ = _write_fixtures(tmp_path)

    with pytest.raises(SystemExit) as exc:
        tool.main([str(dump)], out_path=tmp_path / "out.json")

    assert exc.value.code == 2
    assert "locale" in capsys.readouterr().err
