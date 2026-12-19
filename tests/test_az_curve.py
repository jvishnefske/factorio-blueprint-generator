"""The learning-curve plot: reading loop.csv and drawing the two panels."""

import pytest

from az import curve, replay

FIELDS = [
    "iteration",
    "selfplay_mean_s",
    "selfplay_best_s",
    "cand_eval_mean_s",
    "inc_eval_mean_s",
    "policy_loss",
    "value_loss",
    "val_policy_loss",
    "val_value_loss",
]


def write_run(root):
    log = replay.CsvLog(root / "loop.csv", FIELDS)
    log.row(iteration=0, cand_eval_mean_s=1395.1, inc_eval_mean_s=1395.1, policy_loss=0.1)
    log.row(
        iteration=1,
        selfplay_mean_s=2200.0,
        selfplay_best_s=1380.0,
        cand_eval_mean_s=1390.0,
        inc_eval_mean_s=1395.1,
        policy_loss=0.2,
        value_loss=0.01,
        val_policy_loss=0.3,
        val_value_loss=0.02,
    )
    return root


def test_read_and_series_skip_blank_cells(tmp_path):
    rows = curve.read(write_run(tmp_path) / "loop.csv")
    assert rows[0]["selfplay_mean_s"] is None and rows[1]["selfplay_mean_s"] == 2200.0
    assert curve.series(rows, "selfplay_mean_s") == ([1.0], [2200.0])
    assert curve.series(rows, "cand_eval_mean_s") == ([0.0, 1.0], [1395.1, 1390.0])


def test_the_plot_is_written_next_to_the_run(tmp_path):
    pytest.importorskip("matplotlib")
    write_run(tmp_path)
    out = curve.plot(tmp_path, tmp_path / "c.png", reference_s=1394.0)
    assert out.exists() and out.read_bytes()[:4] == b"\x89PNG"
    assert curve.main([str(tmp_path), "--reference", "1394"]) == 0
    assert (tmp_path / "curve.png").exists()
