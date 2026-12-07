from enum import IntEnum

from .common import ConnectorInterface
from .epanet import EpanetConnector


class Simulator(IntEnum):
    # order must be the same as in .proto
    UNDEFINED = 0
    OPENDARTS = 1
    EPANET = 2


class ConnectorFactory:
    @staticmethod
    def get_connector(simulator: Simulator | int) -> ConnectorInterface:
        match simulator:
            case Simulator.OPENDARTS | Simulator.OPENDARTS.value:
                from .open_darts import OpenDartsConnector

                return OpenDartsConnector()
            case Simulator.EPANET | Simulator.EPANET.value:
                return EpanetConnector()
            case _:
                raise NotImplementedError()
