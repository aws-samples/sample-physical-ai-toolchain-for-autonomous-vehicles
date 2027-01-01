"""The Reader: every read of the pipeline's state that the CLI's read commands and the UI share. It returns data
only."""

from __future__ import annotations

from pipeline_cli.core.aws import Aws
from pipeline_cli.lib.cache import Builds
from pipeline_cli.lib.jobs import Jobs
from pipeline_cli.lib.runs import Runs
from pipeline_cli.lib.sfn import Executions
from pipeline_cli.lib.store import CtxPool, Store, Ttl

FINAL_RESULTS = 100  # two boards of BOARD_RUNS rows (lib.bench _results)
ROW_POOL = 8


class Reader(Store, Executions, Runs, Jobs, Builds):
    """Reads through one read-only session and caches every value. final_results stay in memory only (PhysicalAI-AV
    results), in a small Ttl because a batch's runs.json can be large. row_pool runs table rows that wait on pool
    (recording.ingest_rows): never build such a table from a task of pool, or it waits on itself."""

    def __init__(self, aws: Aws, *, pool_size: int = 16, stale: float = 0):
        self.aws = aws
        self.cache = Ttl(stale=stale)
        self.final_results = Ttl(limit=FINAL_RESULTS)
        self.pool = CtxPool(max_workers=pool_size)
        self.row_pool = CtxPool(max_workers=ROW_POOL)
