"""Bot orchestrator: a priority queue of headless game jobs with preempting save/resume.

See live/ORCHESTRATOR.md. Modules: db (SQLite state), spec (job specs, config),
protocol (daemon <-> worker files and signals), ckpt (headless checkpoint format),
runner (process start/adopt/signal), scheduler (pure policy), daemon, worker, cli.
"""
