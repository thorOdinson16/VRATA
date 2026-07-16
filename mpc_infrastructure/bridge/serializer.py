"""
Serialization utilities for exchanging data with MP-SPDZ.
"""

from __future__ import annotations

from pathlib import Path

from numerical_methods.mpc_bridge.local_contributions import (
    LocalContribution,
)


class MPCSerializer:
    """Serialize and deserialize MP-SPDZ protocol inputs and outputs."""

    def __init__(self, player_data_dir: Path) -> None:
        self._player_data_dir = Path(player_data_dir)

    @property
    def player_data_dir(self) -> Path:
        """Return the MP-SPDZ Player-Data directory."""
        return self._player_data_dir

    def input_path(self, player: int) -> Path:
        """Return the MP-SPDZ input file for a player."""
        return self.player_data_dir / f"Input-P{player}-0"

    def write_inputs(
        self,
        contributions: list[LocalContribution],
    ) -> None:
        """
        Write one MP-SPDZ input file per operator.
        """

        self.player_data_dir.mkdir(parents=True, exist_ok=True)

        for player, contribution in enumerate(contributions):
            with self.input_path(player).open(
                "w",
                encoding="utf-8",
            ) as fp:
                fp.write(f"{contribution.n_f}\n")
                fp.write(f"{contribution.S1_x}\n")
                fp.write(f"{contribution.S2_x}\n")
                fp.write(f"{contribution.S3}\n")

    def parse_output(
        self,
        output: str,
    ) -> LocalContribution:
        """
        Parse MP-SPDZ stdout into a LocalContribution.
        """

        numeric_values = []

        for line in output.splitlines():

            line = line.strip()

            if not line:
                continue

            try:
                float(line)
                numeric_values.append(line)
            except ValueError:
                continue

        if len(numeric_values) < 4:
            raise ValueError(
                f"Expected at least 4 numeric outputs, got {len(numeric_values)}."
            )

        return LocalContribution(
            n_f=int(float(numeric_values[0])),
            S1_x=float(numeric_values[1]),
            S2_x=float(numeric_values[2]),
            S3=float(numeric_values[3]),
        )