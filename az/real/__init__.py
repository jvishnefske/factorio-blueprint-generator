"""AlphaZero-style learning against the real headless Factorio server (docs/AZ-REAL.md).

The real game is the only evaluator: every episode outcome here was measured on a headless
2.0.77 server driven by the LAN protocol bot. The macro-world of ``az/macro.py`` is used only
as a search surrogate that is corrected by real transitions.
"""
