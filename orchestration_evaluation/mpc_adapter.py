"""
orchestration_evaluation/mpc_adapter.py

Real-MPC adapter for the orchestration loop (Phase 3).

Does NOT modify anything in mpc_infrastructure/ -- reuses Person 2's
MPCRunner and MPCSerializer classes exactly as delivered. Three problems
with calling SecureAggregator.aggregate() directly, worked around here
instead of in their code (team decision: their code is final):

  1. SecureAggregator.aggregate() recompiles the MP-SPDZ program on
     EVERY call. Our Newton loop calls the aggregator once per
     iteration -- compiling every iteration would dominate runtime and
     make "runtime per iteration" measurements meaningless. Fix: this
     adapter compiles once at construction, then only calls
     runner.run() (not compile_program()) per iteration.

  2. The shipped protocol (secure_aggregation.mpc) hardcodes
     NUM_OPERATORS = 2, but we have 3 real operators. Fix: point this
     adapter at mpc_patches/secure_aggregation_3party.mpc (see that
     file's header comment) instead of Person 2's original protocol
     file. Their file is untouched; this is a separate, Person-4-owned
     fork.

  3. Scripts/mascot.sh (Scripts/run-common.sh) launches a hardcoded
     default of 2 parties (`players=${PLAYERS:-2}`) unless a PLAYERS
     environment variable overrides it. With only 2 parties launched,
     a 3-input program hangs / silently produces no output waiting on
     get_input_from(2) that never arrives. MPCRunner.run() calls
     subprocess.run() WITHOUT an explicit env= override, which means
     it inherits our process's environment -- so setting os.environ
     here, before calling their run(), is enough. No changes needed to
     mpc_infrastructure/bridge/runner.py.
"""

from __future__ import annotations

import os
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

# Our 3-party fork, not Person 2's original 2-party file.
PATCHED_PROTOCOL_FILE = Path(__file__).resolve().parent / "mpc_patches" / "secure_aggregation_3party.mpc"
PATCHED_PROGRAM_NAME = "secure_aggregation_3party"  # must match the .mpc file's stem
NUM_PLAYERS = 3

_DATA_SENT_RE = re.compile(r"Global data sent = ([\d.]+) MB")


class RealMPCAggregator:
    """
    Drop-in replacement for aggregate_contributions() (the plaintext
    stand-in used in driver.py) backed by real MP-SPDZ execution.

    Compiles once on construction, then reuses the compiled program for
    every call to aggregate() -- unlike SecureAggregator.aggregate(),
    which recompiles every time.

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

        # Force 3 parties instead of run-common.sh's PLAYERS-unset default of 2.
        os.environ["PLAYERS"] = str(NUM_PLAYERS)

        # Compile ONCE, here, not per aggregate() call.
        self._runner.compile_program(PATCHED_PROTOCOL_FILE)

    def aggregate(self, contributions: list[LocalContribution]) -> LocalContribution:
        if len(contributions) != NUM_PLAYERS:
            raise ValueError(
                f"Expected exactly {NUM_PLAYERS} contributions, got {len(contributions)}"
            )

        self._serializer.write_inputs(contributions)

        result = self._runner.run(self._protocol, PATCHED_PROGRAM_NAME)

        self.call_count += 1
        match = _DATA_SENT_RE.search(result.stdout)
        if match:
            self.total_data_sent_mb += float(match.group(1))

        return self._serializer.parse_output(result.stdout)