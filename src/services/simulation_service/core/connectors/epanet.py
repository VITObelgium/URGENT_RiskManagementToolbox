from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from logger import get_logger

from .common import ConnectorInterface, JsonPath, SimulationResults, SimulationStatus

logger = get_logger("threading-worker", filename=__name__)


class EpanetConnector(ConnectorInterface):
    _objective = "net_heat_gj"
    _result_line = re.compile(r"^EpanetConnector: Type:net_heat_gj, Value:(\S+)$", re.M)

    @staticmethod
    def run(
        config_path: JsonPath,
        user_cost_function_with_default_values: SimulationResults,
        stop: threading.Event | None = None,
        *,
        model_dir: Path | None = None,
    ) -> tuple[SimulationStatus, SimulationResults]:
        defaults = user_cost_function_with_default_values
        if model_dir is None or not (model_dir / "main.py").is_file():
            logger.error("EPANET model archive is missing its main.py entry point.")
            return SimulationStatus.FAILED, defaults

        timeout = float(os.environ.get("WORKER_SIMULATION_TIMEOUT_SECONDS", "900"))
        if stop is not None and stop.is_set():
            return SimulationStatus.FAILED, defaults

        deadline = time.monotonic() + timeout
        try:
            with (
                TemporaryDirectory(prefix="epanet-job-") as scratch_dir,
                subprocess.Popen(
                    [sys.executable, "-u", "main.py", str(Path(config_path).resolve())],
                    cwd=model_dir,
                    env={**os.environ, "TMPDIR": scratch_dir},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    start_new_session=True,
                ) as process,
            ):
                while True:
                    remaining = deadline - time.monotonic()
                    stopped = stop is not None and stop.is_set()
                    if stopped or remaining <= 0:
                        # Kill the entire job, including any runepanet child.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.communicate()
                        if stopped:
                            return SimulationStatus.FAILED, defaults
                        logger.warning(
                            "EPANET worker exceeded its %.1f s timeout.", timeout
                        )
                        return SimulationStatus.TIMEOUT, defaults
                    try:
                        stdout, stderr = process.communicate(
                            timeout=min(remaining, 0.25)
                        )
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if process.returncode:
                    logger.error("EPANET worker failed: %s", (stderr or stdout)[-4096:])
                    return SimulationStatus.FAILED, defaults
        except OSError as exc:
            logger.error("Could not run the EPANET worker: %s", exc)
            return SimulationStatus.FAILED, defaults

        if stderr.strip():
            logger.warning("EPANET worker: %s", stderr.strip()[-4096:])
        matches = EpanetConnector._result_line.findall(stdout)
        try:
            if len(matches) != 1:
                raise ValueError("expected exactly one objective result")
            value = float(matches[0])
            if not math.isfinite(value):
                raise ValueError("objective is not finite")
        except ValueError as exc:
            logger.error("Invalid EPANET worker output: %s", exc)
            return SimulationStatus.FAILED, defaults
        return SimulationStatus.SUCCESS, {**defaults, EpanetConnector._objective: value}
