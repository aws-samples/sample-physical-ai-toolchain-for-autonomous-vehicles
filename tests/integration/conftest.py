"""Pytest config for tests/integration — registers the `integration` marker.

Kept local to this directory to avoid polluting the repo-root conftest (which
handles per-module sys.modules isolation for synth tests).
"""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: integration tests that talk to live AWS (require credentials)",
    )
