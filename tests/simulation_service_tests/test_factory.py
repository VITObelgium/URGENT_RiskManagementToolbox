import subprocess
import sys

import pytest

from services.simulation_service.core.connectors.epanet import EpanetConnector
from services.simulation_service.core.connectors.factory import (
    ConnectorFactory,
    Simulator,
)
from services.simulation_service.core.connectors.open_darts import OpenDartsConnector


@pytest.mark.parametrize(
    "simulator, expected_result",
    [
        (Simulator.OPENDARTS, OpenDartsConnector),  # Valid case: OPENDARTS connector
        (Simulator.EPANET, EpanetConnector),
        (Simulator.UNDEFINED, NotImplementedError),  # Invalid case
        (999, NotImplementedError),  # Invalid simulator (not in enum)
    ],
)
def test_get_connector(simulator, expected_result) -> None:  # type: ignore
    if issubclass(expected_result, Exception):
        # Handle cases where exception is expected
        with pytest.raises(expected_result):
            ConnectorFactory.get_connector(simulator)
    else:
        # Handle valid cases where a connector is expected
        connector = ConnectorFactory.get_connector(simulator)
        assert isinstance(connector, expected_result), (
            f"Expected {expected_result}, but got {type(connector)}"
        )


def test_epanet_worker_does_not_load_open_darts() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

from services.simulation_service.core.infrastructure.worker.src import (
    _simulation_worker_grpc_thread,
)
from services.simulation_service.core.connectors.factory import ConnectorFactory, Simulator

ConnectorFactory.get_connector(Simulator.EPANET)
assert _simulation_worker_grpc_thread.main
assert "services.simulation_service.core.connectors.open_darts" not in sys.modules
""",
        ],
        check=True,
        timeout=20,
    )
