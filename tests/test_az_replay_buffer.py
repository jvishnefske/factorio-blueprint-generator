"""The on-disk replay buffer, the learning-rate schedule and the CSV log."""

import numpy as np
import pytest

from az import replay


def shard(root, name, n, fill):
    f = np.full((n, 4), fill, dtype=np.float32)
    p = np.full((n, 3), 1 / 3, dtype=np.float32)
    v = np.full(n, -fill, dtype=np.float32)
    return replay.write_shard(root, name, f, p, v)


def test_write_load_roundtrip_in_name_order_and_window(tmp_path):
    shard(tmp_path, "it0000-w00", 5, 1.0)
    shard(tmp_path, "it0001-w00", 3, 2.0)
    shard(tmp_path, "it0002-w00", 2, 3.0)
    assert [p.name for p in replay.shards(tmp_path)] == [
        "it0000-w00.npz",
        "it0001-w00.npz",
        "it0002-w00.npz",
    ]
    f, p, v = replay.load_window(tmp_path)
    assert f.shape == (10, 4) and p.shape == (10, 3) and v.shape == (10,)
    f2, _, _ = replay.load_window(tmp_path, last=2)
    assert f2.shape == (5, 4) and f2[0, 0] == 2.0
    f3, _, v3 = replay.load_window(tmp_path, max_samples=4)
    assert len(f3) == 4 and f3[-1, 0] == 3.0 and v3[-1] == -3.0


def test_load_window_without_shards_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        replay.load_window(tmp_path)


def test_cap_deletes_oldest_first_but_keeps_the_newest(tmp_path):
    for i in range(5):
        shard(tmp_path, f"it{i:04d}-w00", 100, float(i))
    one = replay.shards(tmp_path)[0].stat().st_size
    gone = replay.enforce_cap(tmp_path, cap=2 * one + 10)
    assert [p.name for p in gone] == ["it0000-w00.npz", "it0001-w00.npz", "it0002-w00.npz"]
    assert [p.name for p in replay.shards(tmp_path)] == ["it0003-w00.npz", "it0004-w00.npz"]
    assert replay.enforce_cap(tmp_path, cap=0)[0].name == "it0003-w00.npz"
    assert len(replay.shards(tmp_path)) == 1  # the newest always stays


def test_nothing_is_written_when_the_disk_is_nearly_full(tmp_path, monkeypatch):
    assert replay.disk_ok(tmp_path, min_free=1)
    assert replay.disk_ok(tmp_path / "not" / "yet" / "made", min_free=1)
    monkeypatch.setattr(replay, "MIN_FREE_BYTES", 1 << 62)
    monkeypatch.setattr(replay, "disk_ok", lambda p, min_free=1 << 62: False)
    assert shard(tmp_path, "it0000-w00", 5, 1.0) is None
    assert replay.shards(tmp_path) == []


def test_half_written_shards_are_ignored(tmp_path):
    shard(tmp_path, "it0000-w00", 2, 1.0)
    (tmp_path / "it0001-w00.tmp.npz").write_bytes(b"partial")
    assert [p.name for p in replay.shards(tmp_path)] == ["it0000-w00.npz"]


def test_lr_schedule_warms_up_then_decays_to_the_floor():
    assert replay.lr_at(0, 100, 1e-3, warmup=10) == pytest.approx(1e-4)
    assert replay.lr_at(9, 100, 1e-3, warmup=10) == pytest.approx(1e-3)
    assert replay.lr_at(10, 100, 1e-3, warmup=10) == pytest.approx(1e-3)
    mid = replay.lr_at(55, 100, 1e-3, warmup=10)
    assert 5e-4 < mid < 6e-4
    assert replay.lr_at(100, 100, 1e-3, warmup=10) == pytest.approx(5e-5)
    assert replay.lr_at(5, 0, 1e-3) == 1e-3


def test_csv_log_writes_the_header_once_and_rejects_unknown_columns(tmp_path):
    path = tmp_path / "sub" / "log.csv"
    log = replay.CsvLog(path, ["a", "b"])
    log.row(a=1, b=2)
    log2 = replay.CsvLog(path, ["a", "b"])
    log2.row(a=3)
    assert path.read_text().splitlines() == ["a,b", "1,2", "3,"]
    with pytest.raises(KeyError):
        log.row(c=1)
