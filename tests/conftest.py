def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "game: runs a real headless Factorio server (slow; needs the nix store binary)",
    )
    config.addinivalue_line(
        "markers",
        "slow: executes a whole compiled mission in the simulator (minutes, no game)",
    )
