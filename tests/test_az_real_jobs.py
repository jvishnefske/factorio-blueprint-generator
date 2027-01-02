"""az/real/jobs.py: job construction, outcomes, pairing and the promotion decision."""

from __future__ import annotations

import pytest

from az import macro
from az.real import jobs


def test_reference_job_argv_and_meta(tmp_path):
    spec = jobs.Spec("r1", "reference", tags=(("role", "baseline"),))
    job = jobs.episode_job(spec, tmp_path, tmp_path / "lan", python="py")
    assert job.argv[:3] == ["py", "-m", "az.real.episode"]
    assert "--reference" in job.argv and "--speed" not in job.argv
    assert job.workdir == tmp_path / "episodes" / "r1"
    assert job.meta["pristine"] is True and job.meta["role"] == "baseline"
    cmd = job.command(1, {"port": 36001, "oracle_port": 36101, "rcon_port": 36201})
    assert cmd[cmd.index("--port") + 1] == "36001" and cmd[cmd.index("--rcon-port") + 1] == "36201"


def test_search_job_options(tmp_path):
    spec = jobs.Spec("s1", "search", net="n.npz", residual="r.json", sims=32, noise=True, seed=5)
    spec = jobs.Spec(**{**spec.__dict__, "speed": 8.0, "shard": True})
    job = jobs.episode_job(spec, tmp_path, tmp_path)
    a = job.argv
    assert a[a.index("--net") + 1] == "n.npz" and a[a.index("--sims") + 1] == "32"
    assert "--noise" in a and a[a.index("--speed") + 1] == "8.0"
    assert a[a.index("--shard-dir") + 1] == str(tmp_path / "replay")
    assert job.meta["pristine"] is False
    quiet = jobs.episode_job(jobs.Spec("s2", "search", net="n.npz"), tmp_path, tmp_path)
    assert "--noise" not in quiet.argv and "--residual" not in quiet.argv
    assert "--guide-bonus" not in quiet.argv and "--temp-moves" not in quiet.argv
    spec2 = jobs.Spec(
        "s3", "search", net="n", noise=True, guide_bonus=0.5, temp_moves=6, temp_high=0.6
    )
    a2 = jobs.episode_job(spec2, tmp_path, tmp_path).argv
    assert a2[a2.index("--guide-bonus") + 1] == "0.5" and a2[a2.index("--temp-moves") + 1] == "6"
    assert a2[a2.index("--temp-high") + 1] == "0.6" and "--dirichlet-frac" in a2


def test_a_job_names_its_backend_only_when_it_is_not_the_lan_default(tmp_path):
    lan = jobs.episode_job(jobs.Spec("a", "reference"), tmp_path, tmp_path)
    assert "--backend" not in lan.argv and lan.meta["backend"] == "lan"
    for kind, pristine in (("headless", False), ("gui", True)):
        job = jobs.episode_job(jobs.Spec("b", "reference", backend=kind), tmp_path, tmp_path)
        assert job.argv[job.argv.index("--backend") + 1] == kind
        # the console-driven game is never pristine, whatever its speed
        assert job.meta["backend"] == kind and job.meta["pristine"] is pristine


def test_bad_specs_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        jobs.episode_job(jobs.Spec("x", "search"), tmp_path, tmp_path)
    with pytest.raises(ValueError):
        jobs.episode_job(jobs.Spec("x", "magic"), tmp_path, tmp_path)


def test_outcome_counts_failures_as_the_worst_time():
    ok = {"status": "ok", "result": {"ok": True, "goal_time_s": 1500.5}}
    assert jobs.outcome_s(ok) == 1500.5
    assert jobs.outcome_s({"status": "failed", "result": None}) == macro.MAX_TIME
    assert (
        jobs.outcome_s({"status": "ok", "result": {"ok": False, "goal_time_s": 9}})
        == macro.MAX_TIME
    )
    assert (
        jobs.outcome_s({"status": "ok", "result": {"ok": True, "goal_time_s": None}})
        == macro.MAX_TIME
    )


def test_final_records_keep_the_last_and_ignore_started():
    recs = [
        {"id": "a", "status": "started"},
        {"id": "a", "status": "interrupted"},
        {"id": "a", "status": "failed"},
        {"id": "a", "status": "ok", "result": {}},
        {"id": "b", "status": "started"},
    ]
    got = jobs.final_records(recs)
    assert set(got) == {"a"} and got["a"]["status"] == "ok"


def test_pairs_and_paired_outcomes():
    pairs = jobs.pair_ids(3, 2)
    assert pairs[0] == ("it003-eval00-cand", "it003-eval00-inc")
    assert jobs.interleave(pairs)[:2] == list(pairs[0])
    fin = {
        c: {"status": "ok", "result": {"ok": True, "goal_time_s": 100.0 + i}}
        for i, (c, _) in enumerate(pairs)
    }
    fin.update(
        {i: {"status": "ok", "result": {"ok": True, "goal_time_s": 110.0}} for _, i in pairs}
    )
    cand, inc = jobs.paired_outcomes(fin, pairs)
    assert cand == [100.0, 101.0] and inc == [110.0, 110.0]
    del fin[pairs[1][1]]
    assert jobs.paired_outcomes(fin, pairs) is None


def test_promotion_decision_and_reach_rate():
    inc = [100.0, 102.0, 98.0, 101.0, 99.0, 103.0]
    cand = [x - 6.0 - i * 0.2 for i, x in enumerate(inc)]
    d = jobs.promotion(cand, inc, alpha=0.05, min_gain_s=2.0)
    assert d["promote"] and d["n"] == 6 and d["wins"] == 6 and d["ci"][0] > 2.0
    assert not jobs.promotion(cand, inc, alpha=0.05, min_gain_s=50.0)["promote"]
    assert jobs.reach_rate([100.0, macro.MAX_TIME]) == 0.5 and jobs.reach_rate([]) == 0.0
    assert "inc_mean_s" in jobs.CURVE_FIELDS


def test_time_scale_reaches_the_episode_and_the_returns(tmp_path):
    from az.real import agent

    job = jobs.episode_job(jobs.Spec("t", "reference", time_scale=0.5), tmp_path, tmp_path)
    assert job.argv[job.argv.index("--time-scale") + 1] == "0.5"
    assert job.meta["time_scale"] == 0.5
    assert (
        "--time-scale" not in jobs.episode_job(jobs.Spec("u", "reference"), tmp_path, tmp_path).argv
    )
    trace = [{"dt_real": 36.0}]
    assert agent.real_returns(trace, True, 0.5)[0] == -18.0 / macro.T_SCALE


def test_plan_agent_jobs_need_a_plan_file(tmp_path):
    job = jobs.episode_job(jobs.Spec("p", "plan", plan_file="x.json"), tmp_path, tmp_path)
    assert job.argv[job.argv.index("--plan-file") + 1] == "x.json"
    assert job.meta["plan_file"] == "x.json"
    with pytest.raises(ValueError):
        jobs.episode_job(jobs.Spec("p", "plan"), tmp_path, tmp_path)


def test_final_records_drop_retracted_jobs():
    recs = [
        {"id": "a", "status": "failed"},
        {"id": "a", "status": "retracted"},
        {"id": "b", "status": "ok"},
        {"status": "retracted"},
    ]
    assert set(jobs.final_records(recs)) == {"b"}
