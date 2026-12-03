"""
orchestration_evaluation/docker_mpc_adapter.py

Phase 4: network-separated variant of mpc_adapter.RealMPCAggregator.

RealMPCAggregator is "real MPC" cryptographically (genuine MASCOT,
genuine secret sharing) but not in deployment: all three parties are
processes on ONE machine, spawned by a single Scripts/mascot.sh call,
sharing one Player-Data/ folder. Nothing at the OS level stops one
process from opening another party's input file -- the isolation is
"the protocol doesn't do that," not "the process can't."

DockerMPCAggregator closes that gap:
  - Each party runs in its own container (docker/docker-compose.yml),
    with its OWN bind-mounted directory containing ONLY that party's
    input file and private key (plus everyone's public certs, which
    is the real MP-SPDZ trust model). party1's container has no path
    to operator 0's or operator 2's raw data.
  - Parties rendezvous over an isolated Docker bridge network via
    container DNS (party0/party1/party2), not localhost.
  - This requires bypassing Scripts/mascot.sh (see docker/entrypoint.sh
    for why) and driving mascot-party.x directly per MP-SPDZ's
    documented multi-host model: player 0 is the coordination server,
    other players are told its hostname via -h.

Interface deliberately mirrors RealMPCAggregator exactly (aggregate()
takes/returns the same types) so driver_mpc.py can swap aggregators
with a one-line import change.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from mpc_infrastructure.bridge.runner import MPCRunner
from mpc_infrastructure.bridge.serializer import MPCSerializer
from mpc_infrastructure.config.settings import (
    MP_SPDZ_ROOT,
    PLAYER_DATA_DIR,
    PROTOCOL_NAME,
    DEFAULT_PROTOCOL,
)
from numerical_methods.mpc_bridge.local_contributions import LocalContribution

DOCKER_DIR = Path(__file__).resolve().parent / "docker"
COMPOSE_FILE = DOCKER_DIR / "docker-compose.yml"
NUM_PLAYERS = 3
PARTY_NAMES = [f"party{i}" for i in range(NUM_PLAYERS)]

HOSTS_FILENAME = "HOSTS"

# Match ONLY the "Global data sent = X MB (all parties)" line. Every party
# prints both its own "Data sent = Y MB (party i only)" line and the same
# all-party global total; matching both and summing over all three parties
# previously inflated the reported figure by exactly 4x (3*Y + 3*X = 4*X).
_DATA_SENT_RE = re.compile(r"Global data sent\s*=\s*([\d.]+)\s*MB", re.IGNORECASE)


def _cleanup_stale_containers_and_network() -> None:
    """Remove orphaned containers and network from a prior killed run.

    When a run is interrupted (Ctrl-C, OOM, etc.), `docker compose run`
    containers may not be cleaned up. Their presence claims DNS aliases
    (party0/party1/party2) on the network, preventing a fresh run from
    registering those aliases on its own containers. Runs once, at
    DockerMPCAggregator construction -- NOT per aggregate() call, since
    a full driver run makes ~27 aggregate() calls and tearing the
    network down/up between them races against the run's own
    in-flight containers.
    """

    result = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "name=docker-party"],
        capture_output=True, text=True,
    )
    stale_ids = result.stdout.strip().splitlines()
    if stale_ids:
        subprocess.run(
            ["docker", "rm", "-f", *stale_ids],
            capture_output=True,
        )

    # Also remove the network -- container removal alone doesn't free the
    # network's DNS aliases if the network itself lingers from a killed
    # run. A fresh `docker compose run` will recreate it on next use.
    subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE_FILE), "down"],
        cwd=DOCKER_DIR,
        capture_output=True,
    )


class DockerMPCAggregator:
    """Drop-in replacement for RealMPCAggregator, backed by three
    network-separated Docker containers."""

    def __init__(self) -> None:
        self.call_count = 0
        self.total_data_sent_mb = 0.0

        # Clean up any leftover containers/network from a PREVIOUS killed
        # run, once, here at construction. This used to run at the top of
        # every aggregate() call instead -- which meant every one of the
        # ~27 calls in a full driver run tore down and recreated the
        # network mid-run, racing its own just-started containers against
        # `docker compose down`'s teardown. That race is what caused the
        # 2nd aggregate() call to hang waiting on a network that was
        # simultaneously being removed by the 1st call's cleanup-on-next-
        # call code path.
        _cleanup_stale_containers_and_network()

        self._build_image()

        protocol_file = (
            Path(__file__).resolve().parent.parent
            / "mpc_infrastructure"
            / "protocols"
            / f"{PROTOCOL_NAME}.mpc"
        )
        self._mpc_runner = MPCRunner(MP_SPDZ_ROOT)
        self._mpc_runner.compile_program(protocol_file)

    # -- setup -----------------------------------------------------

    def _build_image(self) -> None:
        """Build the shared party image once."""
        subprocess.run(
            ["docker", "compose", "-f", str(COMPOSE_FILE), "build"],
            cwd=DOCKER_DIR,
            check=True,
        )

    def prepare_party_dir(self, player: int, contributions: list[LocalContribution]) -> None:
        """Populate ./docker/party-data/party{player}/ with EXACTLY what
        that party is allowed to see."""

        party_root = DOCKER_DIR / "party-data" / f"party{player}"
        player_data_dst = party_root / "Player-Data"
        programs_dst = party_root / "Programs"
        player_data_dst.mkdir(parents=True, exist_ok=True)
        programs_dst.mkdir(parents=True, exist_ok=True)

        (player_data_dst / f"Input-P{player}-0").write_text(
            f"{contributions[player].n_f}\n"
            f"{contributions[player].S1_x}\n"
            f"{contributions[player].S2_x}\n"
            f"{contributions[player].S3}\n"
        )

        (player_data_dst / HOSTS_FILENAME).write_text("\n".join(PARTY_NAMES) + "\n")

        for cert in PLAYER_DATA_DIR.glob("*.pem"):
            shutil.copy2(cert, player_data_dst / cert.name)
        own_key = PLAYER_DATA_DIR / f"P{player}.key"
        if own_key.exists():
            shutil.copy2(own_key, player_data_dst / own_key.name)

        self._copy_single_program(programs_dst)

    def _copy_single_program(self, programs_dst: Path) -> None:
        """Copy ONLY our program's Bytecode and Schedule files from the
        host compilation into *programs_dst*.

        The old code copied the entire ~/MP-SPDZ/Programs/ tree
        (Bytecode, Schedules, Source, ...) using shutil.copytree with
        dirs_exist_ok=True. That was fragile: a stale Schedule file
        paired with a newer Bytecode file (or vice versa, from
        different compile runs) causes Program::compute_constants to
        read a garbage register-count field and loop infinitely. By
        copying only the specific files for OUR program, immediately
        after a fresh compile (done in __init__), we guarantee a
        consistent pair.
        """

        src_programs = MP_SPDZ_ROOT / "Programs"
        bytecode_src = src_programs / "Bytecode"
        schedule_src = src_programs / "Schedules"

        if not bytecode_src.exists() or not schedule_src.exists():
            return

        bytecode_dst = programs_dst / "Bytecode"
        schedule_dst = programs_dst / "Schedules"
        bytecode_dst.mkdir(parents=True, exist_ok=True)
        schedule_dst.mkdir(parents=True, exist_ok=True)

        for bc in bytecode_src.glob(f"{PROTOCOL_NAME}-*.bc"):
            shutil.copy2(bc, bytecode_dst / bc.name)
        for sch in schedule_src.glob(f"{PROTOCOL_NAME}*.sch"):
            shutil.copy2(sch, schedule_dst / sch.name)

    # -- one MPC call ------------------------------------------------

    def aggregate(self, contributions: list[LocalContribution]) -> LocalContribution:
        if len(contributions) != NUM_PLAYERS:
            raise ValueError(f"Expected exactly {NUM_PLAYERS} contributions, got {len(contributions)}")

        for player in range(NUM_PLAYERS):
            self.prepare_party_dir(player, contributions)

        env = {**os.environ}
        procs = {}

        procs["party0"] = subprocess.Popen(
            ["docker", "compose", "-f", str(COMPOSE_FILE), "run", "--rm", "-T", "--use-aliases", "party0"],
            cwd=DOCKER_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(2)
        for name in PARTY_NAMES[1:]:
            procs[name] = subprocess.Popen(
                ["docker", "compose", "-f", str(COMPOSE_FILE), "run", "--rm", "-T", "--use-aliases", name],
                cwd=DOCKER_DIR,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

        outputs = {}
        stderrs = {}
        errors = {}
        returncodes = {}
        for name, proc in procs.items():
            stdout, stderr = proc.communicate()
            returncodes[name] = proc.returncode
            outputs[name] = stdout
            stderrs[name] = stderr
            if proc.returncode != 0:
                errors[name] = stderr
        if errors:
            report = []
            for name in PARTY_NAMES:
                report.append(
                    f"--- {name} (exit {returncodes[name]}) ---\n"
                    f"stdout:\n{outputs[name]}\n"
                    f"stderr:\n{errors.get(name, '(none -- this party exited 0)')}"
                )
            raise RuntimeError("MPC round failed:\n" + "\n".join(report))
        self.call_count += 1
        # MP-SPDZ's "Data sent" summary line can print to stdout or stderr
        # depending on build/verbosity flags -- search both per party
        # (confirmed via a real run: it was landing on stderr, so this
        # regex silently matched nothing and total_data_sent_mb stayed
        # 0.0000 even on successful runs).
        # The global total is identical on every party, so count it once
        # (from party0) -- summing it across parties would triple-count.
        combined = outputs["party0"] + "\n" + stderrs.get("party0", "")
        match = _DATA_SENT_RE.search(combined)
        if match:
            self.total_data_sent_mb += float(match.group(1))
        serializer = MPCSerializer(DOCKER_DIR / "party-data" / "party0" / "Player-Data")
        return serializer.parse_output(outputs["party0"])