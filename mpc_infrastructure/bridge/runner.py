"""
Utilities for executing MP-SPDZ protocols.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Final


class MPCRunner:
    """Execute MP-SPDZ protocols."""

    def __init__(self, mp_spdz_root: Path):
        self._mp_spdz_root: Final = Path(mp_spdz_root)

    @property
    def mp_spdz_root(self) -> Path:
        """Return the configured MP-SPDZ installation path."""
        return self._mp_spdz_root

    @property
    def program_source_dir(self) -> Path:
        """Return the MP-SPDZ Programs/Source directory."""
        return (
            self._mp_spdz_root
            / "Programs"
            / "Source"
        )

    def protocol_script(self, protocol: str) -> Path:
        """Return the launcher script for a protocol."""
        return (
            self._mp_spdz_root
            / "Scripts"
            / f"{protocol}.sh"
        )

    def protocol_exists(self, protocol: str) -> bool:
        """Check whether the requested launcher exists."""
        return self.protocol_script(protocol).exists()

    def compile_program(
        self,
        protocol_file: Path,
    ) -> None:
        """
        Copy a protocol into MP-SPDZ and compile it.
        """

        destination = (
            self.program_source_dir
            / protocol_file.name
        )

        shutil.copy2(protocol_file, destination)

        subprocess.run(
            [
                "./compile.py",
                protocol_file.stem,
            ],
            cwd=self._mp_spdz_root,
            check=True,
            text=True,
        )

    def run(
        self,
        protocol: str,
        program: str,
    ) -> subprocess.CompletedProcess:
        """
        Execute an MP-SPDZ program.
        """

        script = self.protocol_script(protocol)

        if not script.exists():
            raise FileNotFoundError(
                f"MP-SPDZ launcher not found: {script}"
            )

        return subprocess.run(
            [str(script), program],
            cwd=self._mp_spdz_root,
            check=True,
            text=True,
            capture_output=True,
        )