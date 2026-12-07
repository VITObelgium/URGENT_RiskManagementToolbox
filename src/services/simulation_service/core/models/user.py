from __future__ import annotations

from pydantic import BaseModel, JsonValue

from services.well_management_service import WellDesignServiceResponse


class SimulationCase(BaseModel, extra="forbid"):
    wells: WellDesignServiceResponse
    control_vector: dict[str, float]
    results: dict[str, float]


class EpanetSimulationCase(BaseModel, extra="forbid"):
    epanet_candidate: dict[str, JsonValue]
    control_vector: dict[str, float]
    results: dict[str, float]


class SimulationServiceRequest(BaseModel, extra="forbid"):
    simulation_cases: list[SimulationCase | EpanetSimulationCase]


class SimulationServiceResponse(BaseModel, extra="forbid"):
    simulation_cases: list[SimulationCase | EpanetSimulationCase]
