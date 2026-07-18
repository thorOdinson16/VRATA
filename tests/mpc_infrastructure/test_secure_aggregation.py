from pathlib import Path

from numerical_methods.mpc_bridge.local_contributions import (
    LocalContribution,
)

from mpc_infrastructure.bridge.aggregator import SecureAggregator


def main():

    contributions = [
        LocalContribution(
            n_f=5,
            S1_x=10.5,
            S2_x=20.25,
            S3=30.75,
        ),
        LocalContribution(
            n_f=7,
            S1_x=11.5,
            S2_x=21.25,
            S3=31.75,
        ),
        LocalContribution(
            n_f=3,
            S1_x=8.0,
            S2_x=15.0,
            S3=22.5,
        ),
    ]

    aggregator = SecureAggregator(
        Path.home() / "MP-SPDZ"
    )

    result = aggregator.aggregate(contributions)

    assert result.n_f == 15
    assert result.S1_x == 30.0
    assert result.S2_x == 56.5
    assert result.S3 == 85.0

    print("Secure aggregation integration test passed.")


if __name__ == "__main__":
    main()