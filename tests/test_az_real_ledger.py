"""az/real/ledger.py: an append-only, restartable episode ledger."""

from __future__ import annotations

from az.real.ledger import Ledger


def test_append_and_read_back(tmp_path):
    led = Ledger(tmp_path / "sub" / "ledger.jsonl", clock=lambda: 12.5)
    rec = led.append({"id": "a", "status": "ok", "t": 3})
    assert rec["wall_time"] == 12.5
    assert led.records() == [rec]


def test_missing_file_is_empty(tmp_path):
    assert Ledger(tmp_path / "none.jsonl").records() == []


def test_torn_last_line_and_blank_lines_are_ignored(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"id": "a", "status": "ok"}\n\n[1, 2]\n{"id": "b", "sta')
    led = Ledger(p)
    assert [r["id"] for r in led.records()] == ["a"]
    led.append({"id": "c", "status": "failed"})
    assert led.done_ids() == {"a", "c"}


def test_done_ids_and_pending(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    led.append({"id": "a", "status": "ok"})
    led.append({"id": "b", "status": "failed"})
    led.append({"id": "c", "status": "started"})
    led.append({"status": "ok"})  # no id: never counts
    jobs = [{"id": x} for x in "abcd"]
    assert led.done_ids() == {"a", "b"}
    assert led.done_ids(include_failed=False) == {"a"}
    assert [j["id"] for j in led.pending(jobs)] == ["c", "d"]
    assert [j["id"] for j in led.pending(jobs, include_failed=False)] == ["b", "c", "d"]


def test_a_retracted_record_makes_the_job_pending_again(tmp_path):
    led = Ledger(tmp_path / "l.jsonl")
    led.append({"id": "a", "status": "failed"})
    led.append({"id": "b", "status": "ok"})
    led.retract("a", "torn read of server memory")
    assert led.done_ids() == {"b"}
    assert [j["id"] for j in led.pending([{"id": "a"}, {"id": "b"}])] == ["a"]
    led.append({"id": "a", "status": "ok"})
    assert led.done_ids() == {"a", "b"}
