"""Reproducible archival media investigations."""

__version__ = "0.2.0"


def run_case(case, output):
    """Run a local JSON case and return its evidence record."""
    from .runner import run_case as run

    return run(case, output)
