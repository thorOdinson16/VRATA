"""
orchestration_evaluation/mpc_adapter.py

Real-MPC adapter for the orchestration loop (Phase 3).

Does NOT modify anything in mpc_infrastructure/ -- reuses Person 2's
MPCRunner and MPCSerializer classes exactly as delivered. Issues that
required workarounds here have since been fixed at the source:

  1. SecureAggregator.aggregate() no longer recompiles on every call
     -- the lazy-once compilation fix was applied upstream in
     mpc_infrastructure/bridge/aggregator.py. This adapter still
     compiles once in __init__ and only calls runner.run() per
     iteration, but now SecureAggregator itself does the same.

  2. The shipped protocol (secure_aggregation.mpc) hardcoded
     NUM_OPERATORS = 2 -- FIXED upstream, now 3. The former
     mpc_patches/ fork is deleted; this adapter points at the
     canonical protocol file.

  3. MPCRunner.run() now accepts a num_players argument and
     explicitly sets PLAYERS in the subprocess environment, so
     callers don't need to remember to export it. The old
     os.environ["PLAYERS"] side effect is removed.
"""

from __future__ import annotations

import re
from pathlib import Path

from mpc_infrastructure.bridge.runner import MPCRunner
from mpc_infrastructure.bridge.serializer import MPCSerializer
from mpc_infrastructure.config.settings import (
    MP_SPDZ_ROOT,
    PLAYER_DATA_DIR,
    DEFAULT_PROTOCOL,
)
from numerical_methods.mpc_bridge.local_contributions import LocalContribution

PATCHED_PROTOCOL_FILE = Path(__file__).resolve().parent.parent / "mpc_infrastructure" / "protocols" / "secure_aggregation.mpc"
PATCHED_PROGRAM_NAME = "secure_aggregation"  # must match the .mpc file's stem
NUM_PLAYERS = 3

_DATA_SENT_RE = re.compile(r"Global data sent = ([\d.]+) MB")


class RealMPCAggregator:
    """
    Drop-in replacement for aggregate_contributions() (the plaintext
    stand-in used in driver.py) backed by real MP-SPDZ execution.

    Compiles once on construction, then reuses the compiled program for
    every call to aggregate().

    Tracks cumulative communication cost (MB sent, across all parties)
    and call count, parsed from MP-SPDZ's own "Global data sent" report
    -- useful for the "communication cost per round" evaluation metric.
    """

    def __init__(
        self,
        mp_spdz_root: Path = MP_SPDZ_ROOT,
        protocol: str = DEFAULT_PROTOCOL,
    ) -> None:
        self._runner = MPCRunner(mp_spdz_root)
        self._serializer = MPCSerializer(PLAYER_DATA_DIR)
        self._protocol = protocol

        self.call_count = 0
        self.total_data_sent_mb = 0.0

        self._runner.compile_program(PATCHED_PROTOCOL_FILE)

    def aggregate(self, contributions: list[LocalContribution]) -> LocalContribution:
        if len(contributions) != NUM_PLAYERS:
            raise ValueError(
                f"Expected exactly {NUM_PLAYERS} contributions, got {len(contributions)}"
            )

        self._serializer.write_inputs(contributions)

        result = self._runner.run(
            self._protocol,
            PATCHED_PROGRAM_NAME,
            num_players=NUM_PLAYERS,
        )

        self.call_count += 1
        match = _DATA_SENT_RE.search(result.stdout)
        if match:
            self.total_data_sent_mb += float(match.group(1))

        return self._serializer.parse_output(result.stdout)