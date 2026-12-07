import pytest

from services.simulation_service.core.connectors.common import SimulationStatus
from services.simulation_service.core.connectors.epanet import EpanetConnector


@pytest.mark.parametrize(
    ("script", "expected_status", "expected_result"),
    [
        (
            "print('EpanetConnector: Type:net_heat_gj, Value:-1.25e-3')",
            SimulationStatus.SUCCESS,
            {"net_heat_gj": -0.00125},
        ),
        (
            "print('EpanetConnector: Type:net_heat_gj, Value:nan')",
            SimulationStatus.FAILED,
            {},
        ),
        (
            "import time; time.sleep(10)",
            SimulationStatus.TIMEOUT,
            {},
        ),
    ],
)
def test_connector_result_and_timeout(
    tmp_path, monkeypatch, script, expected_status, expected_result
):
    (tmp_path / "main.py").write_text(script, encoding="utf-8")
    config = tmp_path / "candidate.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setenv(
        "WORKER_SIMULATION_TIMEOUT_SECONDS",
        "0.25" if expected_status == SimulationStatus.TIMEOUT else "10",
    )

    assert EpanetConnector.run(str(config), {}, model_dir=tmp_path) == (
        expected_status,
        expected_result,
    )
