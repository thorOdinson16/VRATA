from pathlib import Path

from mpc_infrastructure.bridge.runner import MPCRunner


runner = MPCRunner(Path.home() / "MP-SPDZ")

print(runner.protocol_exists("mascot"))
print(runner.protocol_exists("semi"))