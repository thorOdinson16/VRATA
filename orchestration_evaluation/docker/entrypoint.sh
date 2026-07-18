#!/usr/bin/env bash
# orchestration_evaluation/docker/entrypoint.sh
#
# Runs ONE party of the MASCOT protocol directly against mascot-party.x,
# per MP-SPDZ's documented multi-host networking model. Deliberately
# does NOT go through Scripts/mascot.sh -- that script is a
# single-machine convenience wrapper that spawns all N parties as local
# subprocesses from one invocation (why: run-common.sh loops `PLAYERS`
# and backgrounds each process on localhost). Using it here would mean
# one container silently running all three "operators", which defeats
# the entire point of this compose setup.
#
# Uses MP-SPDZ's *static ip-file* networking mode (--ip-file-name),
# NOT the coordination-server mode (-h/--hostname). Coordination-server
# mode has party 0 register its OWN address with its OWN server thread
# to be rebroadcast to the others -- since that registration happens
# locally (party 0 talking to itself), it registers as 127.0.0.1. That
# is correct on Phase 3's single host but meaningless once party 0 is
# a separate container: party1/party2 got told "party0 lives at
# 127.0.0.1" and tried connecting to their OWN loopback, which
# obviously isn't listening. ip-file mode has every party read a
# static, identical list of hostnames instead of relying on any
# self-reported address, which sidesteps the problem entirely --
# each party's Docker DNS name in the list resolves to its real
# container IP for everyone. See
# https://mp-spdz.readthedocs.io/en/latest/networking.html
# ("two ways of communicating hosts", option 2) and MP-SPDZ's
# Names::init(player, pnb, hostsfile, players) for the file format:
# one `<hostname>[:<port>]` per line, ordered by player number, same
# file content required on every party.
#
# Required env vars (set per-service in docker-compose.yml):
#   PLAYER_ID    -- 0, 1, or 2
#   NUM_PLAYERS  -- 3
#   PROGRAM      -- secure_aggregation_3party
#   PORT_BASE    -- default 5000, must match across all 3 containers
#   IP_FILE      -- path to the hosts file (docker_mpc_adapter.py's
#                    prepare_party_dir() writes this into each party's
#                    bind-mounted Player-Data/, identical content for
#                    all three -- see its HOSTS_FILENAME constant)
set -euo pipefail

: "${PLAYER_ID:?PLAYER_ID env var required}"
: "${NUM_PLAYERS:=3}"
: "${PROGRAM:=secure_aggregation_3party}"
: "${PORT_BASE:=5000}"
: "${IP_FILE:=/mp-spdz/Player-Data/HOSTS}"

cd /mp-spdz

ARGS=(
    "${PLAYER_ID}"
    "${PROGRAM}"
    -N "${NUM_PLAYERS}"
    -pn "${PORT_BASE}"
    -ip "${IP_FILE}"
    -v
    -v
)

echo "[party${PLAYER_ID}] exec ./mascot-party.x ${ARGS[*]}" >&2
exec stdbuf -oL -eL ./mascot-party.x "${ARGS[@]}"
