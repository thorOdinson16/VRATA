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

STATUS: structurally complete, NOT yet run end-to-end against a real
MP-SPDZ build in this pass -- building mascot-party.x from source
inside three fresh containers is a genuinely long build and wasn't
attempted here (see docker/README.md). Validate on the dev machine
where MP-SPDZ is already built before relying on numbers from this
path. Two things specifically to verify against your MP-SPDZ version
before trusting output:
  1. The "Global data sent" regex below -- in the single-process
     mascot.sh path there's one combined summary line; split across
     three separate party processes, each one only reports its own
     traffic, so this sums per-party lines instead. Confirm the actual
     line format your mascot-party.x prints (`grep -i "data sent"` on
     a real run) and adjust _DATA_SENT_RE if it differs.
  2. Player 0's stdout is treated as authoritative for the output
     values (all four values are `.reveal()`-ed in the .mpc program,
     so any party's stdout should agree, but only party 0's is parsed
     here).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from mpc_infrastructure.bridge.serializer import MPCSerializer
from mpc_infrastructure.config.settings import PLAYER_DATA_DIR
from numerical_methods.mpc_bridge.local_contributions import LocalContribution

DOCKER_DIR = Path(__file__).resolve().parent / "docker"
COMPOSE_FILE = DOCKER_DIR / "docker-compose.yml"
NUM_PLAYERS = 3
PARTY_NAMES = [f"party{i}" for i in range(NUM_PLAYERS)]

# Written into every party's Player-Data/ dir, identical content each
# time -- MP-SPDZ's ip-file networking mode requires the same file on
# every party (see entrypoint.sh's module docstring for why we use
# this mode instead of -h/coordination-server mode: the latter has
# party 0 self-report its address as 127.0.0.1, which is only valid
# on a single host). Filename must match entrypoint.sh's IP_FILE
# default.
HOSTS_FILENAME = "HOSTS"

# Set defensively: sums every "data sent"-style line across all three
# party outputs. Verify against a real run (see module docstring, item 1)
# and tighten this pattern once you know the exact wording.
_DATA_SENT_RE = re.compile(r"(?:Global d|D)ata sent\s*=\s*([\d.]+)\s*MB", re.IGNORECASE)


class DockerMPCAggregator:
    """
    Drop-in replacement for RealMPCAggregator, backed by three
    network-separated Docker containers instead of three local
    subprocesses sharing one Player-Data/ folder.
    """

    def __init__(self) -> None:
        self.call_count = 0
        self.total_data_sent_mb = 0.0

        self._build_image()

    # -- setup -----------------------------------------------------

    def _build_image(self) -> None:
        """Build the shared party image once. All three services use
        it (docker-compose.yml points all of them at the same
        Dockerfile/context); Compose will only actually build once
        unless the context changed."""
        subprocess.run(
            ["docker", "compose", "-f", str(COMPOSE_FILE), "build"],
            cwd=DOCKER_DIR,
            check=True,
        )
        # NOTE: an earlier version of this method also ran
        # `docker compose up --no-start` here to pre-create the shared
        # network before the three concurrent `run` calls in aggregate()
        # could race to create it themselves. That fixed the race but
        # created a WORSE problem: `up --no-start` pre-creates a
        # persistent (never-started) container per service under the
        # canonical name (docker-party0-1 etc.), which appears to claim
        # that service's DNS alias on the network. The actual running
        # container later spun up by `docker compose run --rm party0`
        # then does NOT get the "party0" alias, so party1/party2 can
        # never resolve it ("Temporary failure in name resolution")
        # even though party0's process is genuinely up and listening.
        # Fixed instead by staggering the launch order in aggregate()
        # -- see the comment there.

    def prepare_party_dir(self, player: int, contributions: list[LocalContribution]) -> None:
        """
        Populate ./docker/party-data/party{player}/ with EXACTLY what
        that party is allowed to see:
          - its own Input-P{player}-0
          - its own private key + everyone's public certs (copied from
            PLAYER_DATA_DIR, which Scripts/setup-ssl.sh 3 already
            populated on the host)
          - the compiled program (Programs/Bytecode, Programs/Schedules)

        Nothing belonging to another operator is copied in.
        """
        party_root = DOCKER_DIR / "party-data" / f"party{player}"
        player_data_dst = party_root / "Player-Data"
        programs_dst = party_root / "Programs"
        player_data_dst.mkdir(parents=True, exist_ok=True)
        programs_dst.mkdir(parents=True, exist_ok=True)

        # Own input only -- write it directly rather than reusing
        # MPCSerializer.write_inputs(), which writes Input-P{i}-0 for
        # every i in whatever list it's given (indexed from 0). That's
        # right for the shared-folder case in mpc_adapter.py, but here
        # it would put all three parties' files in one folder, which
        # defeats the whole point of per-party directories.
        (player_data_dst / f"Input-P{player}-0").write_text(
            f"{contributions[player].n_f}\n"
            f"{contributions[player].S1_x}\n"
            f"{contributions[player].S2_x}\n"
            f"{contributions[player].S3}\n"
        )

        # Static hosts list for ip-file networking mode -- MUST be
        # identical across all three parties' directories (that's the
        # whole point: no self-reported addresses, just a fixed shared
        # list everyone reads the same way). One Docker Compose service
        # name per line, ordered by player number, so PARTY_NAMES[i]
        # is player i's entry -- matches how entrypoint.sh's PLAYER_ID
        # indexes into it.
        (player_data_dst / HOSTS_FILENAME).write_text("\n".join(PARTY_NAMES) + "\n")

        # Own private key + everyone's public cert (real MP-SPDZ trust
        # model: public certs aren't secret, private keys are).
        for cert in PLAYER_DATA_DIR.glob("*.pem"):
            shutil.copy2(cert, player_data_dst / cert.name)
        own_key = PLAYER_DATA_DIR / f"P{player}.key"
        if own_key.exists():
            shutil.copy2(own_key, player_data_dst / own_key.name)

        # Compiled program artifacts (read-only for the container; same
        # for all three parties).
        src_programs = PLAYER_DATA_DIR.parent / "Programs"
        if src_programs.exists():
            shutil.copytree(src_programs, programs_dst, dirs_exist_ok=True)

    # -- one MPC call ------------------------------------------------

    def aggregate(self, contributions: list[LocalContribution]) -> LocalContribution:
        if len(contributions) != NUM_PLAYERS:
            raise ValueError(f"Expected exactly {NUM_PLAYERS} contributions, got {len(contributions)}")

        for player in range(NUM_PLAYERS):
            self.prepare_party_dir(player, contributions)

        env = {**os.environ}
        procs = {}
        # Launch party0 FIRST, alone. Compose creates the shared network
        # lazily, on first use, as part of whichever `docker compose
        # run` call happens to need it first. Launching all three
        # concurrently made all three independently race to create that
        # network -- see _build_image()'s docstring for the two failed
        # approaches already tried (concurrent create -> race; pre-
        # creating via `up --no-start` -> DNS alias goes to the wrong,
        # never-started container). Giving party0 a short head start
        # lets its own run call own the network creation cleanly and
        # register the correct "party0" DNS alias on the container that
        # actually stays running. The fixed delay is deliberately short
        # (network creation itself takes well under a second once
        # uncontested, per earlier logs) -- it is not standing in for
        # "wait until party0 is listening"; that part is still handled
        # by mascot-party.x's own multi-second connection retry.
        # --use-aliases: `docker compose run` creates an ad-hoc container
        # that, unlike one started via `docker compose up`, does NOT
        # register the network alias matching its service name by
        # default -- the alias in docker-compose.yml's `networks:` block
        # only gets applied automatically for `up`-managed containers.
        # Without this flag, party0's own container attaches to
        # vrata-mpc-net just fine (it doesn't need to resolve its own
        # name) but nothing else on the network can ever resolve the
        # hostname "party0", no matter how long they wait -- that's why
        # party1/party2 got "Temporary failure in name resolution" for a
        # full 60s of retries and then hard-failed, while party0 itself
        # sat there listening the whole time with "Timed out waiting for
        # peer". Confirmed via the error text itself: unresolved
        # hostname (DNS-record-doesn't-exist), not connection-refused
        # (DNS resolves, port not up yet) -- the latter is what the
        # earlier network-creation-race stagger fix was actually for,
        # and remains needed independently of this.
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
        errors = {}
        returncodes = {}
        for name, proc in procs.items():
            stdout, stderr = proc.communicate()
            returncodes[name] = proc.returncode
            outputs[name] = stdout
            if proc.returncode != 0:
                errors[name] = stderr

        if errors:
            # Report ALL three parties' output, not just whichever one
            # happened to fail first -- a coordination-server timeout
            # on party0 is a symptom, not the cause; the actual cause is
            # almost always visible in party1/party2's own stdout/stderr
            # (crashed before connecting, cert error, etc.), which the
            # old version of this code never captured.
            report = []
            for name in PARTY_NAMES:
                report.append(
                    f"--- {name} (exit {returncodes[name]}) ---\n"
                    f"stdout:\n{outputs[name]}\n"
                    f"stderr:\n{errors.get(name, '(none -- this party exited 0)')}"
                )
            raise RuntimeError("MPC round failed:\n" + "\n".join(report))

        self.call_count += 1
        for stdout in outputs.values():
            for match in _DATA_SENT_RE.finditer(stdout):
                self.total_data_sent_mb += float(match.group(1))

        serializer = MPCSerializer(DOCKER_DIR / "party-data" / "party0" / "Player-Data")
        return serializer.parse_output(outputs["party0"])
