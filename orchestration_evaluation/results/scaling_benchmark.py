"""
orchestration_evaluation/results/scaling_benchmark.py

Scalability / communication-overhead benchmark for the MASCOT secure
aggregation step (paper Section "Scalability and Communication Overhead",
Table "Per-call MASCOT cost versus number of operators K").

Two experiments, both running the same four-value secure sum as
mpc_infrastructure/protocols/secure_aggregation.mpc:

  1. Party-count sweep: one aggregation per MASCOT session for
     K = 2..8 parties. Measures per-call wall time and MP-SPDZ's
     "Global data sent" figure.
  2. Session amortisation: R sequential aggregations inside ONE MASCOT
     session (R = 1, 3, 9, 27), to separate per-session setup cost from
     the marginal cost of each aggregation. Inputs are fixed in advance,
     so this measures achievable protocol cost, not a full interactive
     Newton-Raphson run.

Usage (from the repo root, MP-SPDZ built at MP_SPDZ_ROOT):
    python3 -m orchestration_evaluation.results.scaling_benchmark
    python3 -m orchestration_evaluation.results.scaling_benchmark --reps 5 --max-parties 8

Side effects on the MP-SPDZ install are undone on exit: Player-Data/
(certificates and input files used by the main pipeline) is backed up
before regenerating certificates for K parties and restored afterwards,
and the temporary benchmark programs are deleted.

Writes orchestration_evaluation/results/scaling.csv with columns
    parties, aggregations, rep, wall_s, data_mb
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from mpc_infrastructure.config.settings import MP_SPDZ_ROOT

RESULTS_DIR = Path(__file__).resolve().parent
SCALING_CSV = RESULTS_DIR / "scaling.csv"
PROGRAM_PREFIX = "vratabench"

_GLOBAL_DATA_RE = re.compile(r"Global data sent\s*=\s*([\d.]+)\s*MB")


def _program_source(parties: int, aggregations: int) -> str:
    """R sequential copies of the secure_aggregation.mpc four-value sum."""
    return f"""from Compiler.types import sint, sfix
from Compiler.library import print_ln

for r in range({aggregations}):
    total_nf = sint(0)
    total_s1 = sfix(0)
    total_s2 = sfix(0)
    total_s3 = sfix(0)
    for player in range({parties}):
        total_nf += sint.get_input_from(player)
        total_s1 += sfix.get_input_from(player)
        total_s2 += sfix.get_input_from(player)
        total_s3 += sfix.get_input_from(player)
    print_ln("%s %s %s %s", total_nf.reveal(), total_s1.reveal(),
             total_s2.reveal(), total_s3.reveal())
"""


def _program_name(parties: int, aggregations: int) -> str:
    return f"{PROGRAM_PREFIX}_k{parties}_r{aggregations}"


def _compile(root: Path, parties: int, aggregations: int) -> str:
    name = _program_name(parties, aggregations)
    (root / "Programs" / "Source" / f"{name}.mpc").write_text(
        _program_source(parties, aggregations)
    )
    subprocess.run(
        ["./compile.py", name], cwd=root, check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return name


def _write_inputs(root: Path, parties: int, aggregations: int, rng: random.Random) -> None:
    for p in range(parties):
        lines = []
        for _ in range(aggregations):
            nf = rng.randint(1, 30)
            s = [round(rng.uniform(1, 1000), 4) for _ in range(3)]
            lines.append(" ".join(str(v) for v in [nf, *s]))
        (root / "Player-Data" / f"Input-P{p}-0").write_text("\n".join(lines) + "\n")


def _run_once(root: Path, program: str, parties: int) -> tuple[float, float]:
    t0 = time.perf_counter()
    result = subprocess.run(
        ["Scripts/mascot.sh", program],
        cwd=root, env={**os.environ, "PLAYERS": str(parties)},
        capture_output=True, text=True, check=True,
    )
    wall = time.perf_counter() - t0
    match = _GLOBAL_DATA_RE.search(result.stdout + "\n" + result.stderr)
    if not match:
        raise RuntimeError(f"No 'Global data sent' line in output of {program}")
    return wall, float(match.group(1))


def _cleanup_programs(root: Path) -> None:
    for sub in ("Source", "Bytecode", "Schedules"):
        for f in (root / "Programs" / sub).glob(f"{PROGRAM_PREFIX}_*"):
            f.unlink()


def run(reps: int, max_parties: int, seed: int, root: Path = MP_SPDZ_ROOT) -> list[dict]:
    configs: list[tuple[int, int, int]] = [(k, 1, reps) for k in range(2, max_parties + 1)]
    configs += [(3, r, reps) for r in (3, 9, 27)]
    configs += [(k, 27, max(1, reps // 2)) for k in (5, max_parties) if k <= max_parties]

    rng = random.Random(seed)
    player_data = root / "Player-Data"
    rows: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp:
        backup = Path(tmp) / "Player-Data"
        shutil.copytree(player_data, backup, symlinks=True)
        try:
            subprocess.run(
                ["Scripts/setup-ssl.sh", str(max_parties)], cwd=root, check=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            for parties, aggregations, n in configs:
                program = _compile(root, parties, aggregations)
                _write_inputs(root, parties, aggregations, rng)
                for rep in range(1, n + 1):
                    wall, mb = _run_once(root, program, parties)
                    row = dict(parties=parties, aggregations=aggregations,
                               rep=rep, wall_s=round(wall, 4), data_mb=mb)
                    rows.append(row)
                    print(f"K={parties} R={aggregations} rep={rep}: "
                          f"{wall:.3f}s {mb:.3f} MB", flush=True)
        finally:
            shutil.rmtree(player_data)
            shutil.copytree(backup, player_data, symlinks=True)
            _cleanup_programs(root)
    return rows


def summarise(rows: list[dict]) -> None:
    groups: dict[tuple[int, int], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["parties"], r["aggregations"]), []).append(r)
    print("\n K   R   data/call MB   MB/K(K-1)   wall/call s     27-call MB")
    for (k, r), g in sorted(groups.items()):
        walls = [x["wall_s"] for x in g]
        mb = g[0]["data_mb"]
        sd = statistics.stdev(walls) if len(walls) > 1 else 0.0
        print(f"{k:2d} {r:3d} {mb:14.3f} {mb / (k * (k - 1)):11.3f} "
              f"{statistics.mean(walls):6.2f} ± {sd:4.2f} {mb * 27:13.1f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--reps", type=int, default=5, help="runs per configuration")
    ap.add_argument("--max-parties", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = run(args.reps, args.max_parties, args.seed)
    with SCALING_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["parties", "aggregations", "rep", "wall_s", "data_mb"])
        w.writeheader()
        w.writerows(rows)
    summarise(rows)
    print(f"\nWrote {SCALING_CSV}")


if __name__ == "__main__":
    main()
