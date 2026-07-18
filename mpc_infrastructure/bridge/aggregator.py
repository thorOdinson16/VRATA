"""
Secure aggregation interface backed by MP-SPDZ.
"""

from __future__ import annotations

from pathlib import Path

from numerical_methods.mpc_bridge.local_contributions import (
    LocalContribution,
)

from mpc_infrastructure.config.settings import (
    PLAYER_DATA_DIR,
    PROTOCOL_NAME,
    DEFAULT_PROTOCOL,
)

from .runner import MPCRunner
from .serializer import MPCSerializer


class SecureAggregator:
    """Aggregate operator contributions using an MPC backend."""

    def __init__(
        self,
        mp_spdz_root: Path,
        protocol: str = DEFAULT_PROTOCOL,
    ) -> None:
        self._runner = MPCRunner(mp_spdz_root)
        self._protocol = protocol
        self._serializer = MPCSerializer(PLAYER_DATA_DIR)
        self._protocol_file = (
            Path(__file__).resolve().parent.parent
            / "protocols"
            / f"{PROTOCOL_NAME}.mpc"
        )
        self._compiled = False

    @property
    def protocol(self) -> str:
        return self._protocol

    def aggregate(
        self,
        contributions: list[LocalContribution],
    ) -> LocalContribution:
        """
        Securely aggregate operator contributions using MP-SPDZ.
        """

        self._serializer.write_inputs(contributions)

        if not self._compiled:
            self._runner.compile_program(self._protocol_file)
            self._compiled = True

        result = self._runner.run(
            self._protocol,
            PROTOCOL_NAME,
            num_players=len(contributions),
        )

        return self._serializer.parse_output(
            result.stdout
        )