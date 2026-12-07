"""Helper functions for the local minewater optimization workflow."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
import json
import math
import os
from pathlib import Path
from typing import Any, Callable
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from loguru import logger

from services.shared import Boundaries
from services.simulation_service import (
    SimulationService,
    simulation_process_context_manager,
)
from services.solution_updater_service import SolutionUpdaterService

from epanet_input import read_global_demand

ObjectiveEvaluator = Callable[[dict[str, Any]], float]
LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> - "
    "<cyan>{module:<30}</cyan> <cyan>{line:<4}</cyan> - "
    "<level>{level:<8}</level> - <level>{message}</level>"
)


@dataclass(frozen=True)
class OptimizationSettings:
    population_size: int
    max_generations: int
    max_stall_generations: int
    worker_count: int
    seed: int | None


def output_paths(
    config_path: Path,
    model_root: Path,
    output_path: Path | None,
    candidate_output_path: Path | None,
) -> tuple[Path, Path, Path]:
    config_path = config_path.resolve()
    if not config_path.parent.is_relative_to(model_root):
        raise ValueError(f"The model directory must be inside {model_root}.")
    result_path = (
        output_path.resolve()
        if output_path is not None
        else config_path.with_name("optimization-results.json")
    )
    candidate_path = (
        candidate_output_path.resolve()
        if candidate_output_path is not None
        else config_path.with_name("minewater-candidate.json")
    )
    if len({config_path, result_path, candidate_path}) != 3:
        raise ValueError(
            "The problem config, converted candidate, and results must use "
            "different file paths."
        )
    return config_path, result_path, candidate_path


def load_problem(config_path: Path) -> dict[str, Any]:
    logger.info("Loading minewater problem configuration from {}.", config_path)
    with config_path.open(encoding="utf-8-sig") as stream:
        problem = json.load(stream)
    if not isinstance(problem, dict):
        raise ValueError("The problem configuration must be a JSON object.")
    return problem


def optimization_settings(problem: dict[str, Any]) -> OptimizationSettings:
    parameters = problem["optimization_parameters"]
    population_size = int(parameters.get("population_size", 10))
    if population_size < 2:
        raise ValueError("population_size must be at least 2 for optimization.")
    max_generations = int(parameters.get("max_generations", 10))
    max_stall_generations = int(parameters.get("max_stall_generations", 10))
    if max_generations < 1 or max_stall_generations < 1:
        raise ValueError("Generation limits must be positive integers.")
    return OptimizationSettings(
        population_size=population_size,
        max_generations=max_generations,
        max_stall_generations=max_stall_generations,
        worker_count=min(simulation_worker_count(problem), population_size),
        seed=parameters.get("seed"),
    )


def simulation_worker_count(problem: dict[str, Any]) -> int:
    count = int(problem.get("simulation_config", {}).get("worker_count", 1))
    if count < 1:
        raise ValueError("worker_count must be a positive integer.")
    return count


def model_archive(payload: dict[str, Any], model_root: Path, model_dir: Path) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for filename in ("main.py", "epanet_input.py", "heat.py"):
            archive.write(model_root / filename, filename)
        for filename in (payload["epanet_template"], payload["global_demand"]["path"]):
            path = model_dir / filename
            archive.write(path, path.relative_to(model_root).as_posix())
    return buffer.getvalue()


@contextmanager
def simulation_workers(
    problem: dict[str, Any], worker_count: int, archive: bytes
) -> Iterator[None]:
    config = problem.get("simulation_config", {})
    worker_timeout = int(config.get("worker_simulation_timeout_seconds", 900))
    server_timeout = int(config.get("server_job_timeout_seconds", 3600))
    if worker_timeout < 1 or server_timeout < worker_timeout:
        raise ValueError(
            "The worker timeout must be positive and the server timeout must "
            "be at least as long as the worker timeout."
        )
    runtime_env = {
        "OPEN_DARTS_RUNNER": "thread",
        "WORKER_SIMULATION_TIMEOUT_SECONDS": str(worker_timeout),
        "SERVER_JOB_TIMEOUT_SECONDS": str(server_timeout),
    }
    old_env = {key: os.environ.get(key) for key in runtime_env}
    os.environ.update(runtime_env)
    try:
        with simulation_process_context_manager(worker_count=worker_count):
            SimulationService.transfer_simulation_model(archive)
            yield
    finally:
        for key, old_value in old_env.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def variable_keys(payload: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (month, well["node_id"])
        for month in sorted(payload["monthly_shares"])
        for well in (*payload["warm_wells"], *payload["cold_wells"])
    ]


def share_caps(
    payload: dict[str, Any], model_dir: Path
) -> dict[tuple[str, str], float]:
    demand_config = payload["global_demand"]
    daily_demand = read_global_demand(
        model_dir / demand_config["path"],
        warm_series=demand_config["warm_series"],
        cold_series=demand_config["cold_series"],
    )
    month_for_day = payload["month_for_day"]
    wells_by_group = (
        ("warm", payload["warm_wells"], daily_demand.warm_m3_h),
        ("cold", payload["cold_wells"], daily_demand.cold_m3_h),
    )
    caps: dict[tuple[str, str], float] = {}

    for month in sorted(set(month_for_day)):
        days = [index for index, value in enumerate(month_for_day) if value == month]
        for group_name, wells, rates in wells_by_group:
            for well in wells:
                share_cap = 1.0
                for day in days:
                    total_rate = rates[day]
                    if total_rate == 0:
                        continue
                    cap_name = (
                        "max_production_rate_m3_h"
                        if total_rate > 0
                        else "max_injection_rate_m3_h"
                    )
                    share_cap = min(share_cap, well[cap_name] / abs(total_rate))
                caps[(month, well["node_id"])] = min(1.0, share_cap)

            group_caps = [caps[(month, well["node_id"])] for well in wells]
            if any(cap <= 0 for cap in group_caps):
                raise ValueError(
                    f"Month {month!r}, {group_name} group has a well with no "
                    "positive feasible share."
                )
            if math.fsum(group_caps) < 1.0 - 1e-10:
                raise ValueError(
                    f"Month {month!r}, {group_name} group cannot distribute its "
                    "full demand without exceeding a well rate cap."
                )
    return caps


def project_capped_simplex(
    values: list[float], upper_bounds: list[float]
) -> list[float]:
    """Project weights onto the nonnegative, capped unit simplex."""
    if len(values) != len(upper_bounds) or not values:
        raise ValueError("Share weights and bounds must have the same nonzero length.")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Share weights must be finite.")
    if any(not math.isfinite(bound) or bound < 0 for bound in upper_bounds):
        raise ValueError("Share bounds must be finite and nonnegative.")
    if math.fsum(upper_bounds) < 1.0 - 1e-10:
        raise ValueError("Share bounds cannot accommodate a unit total.")

    low = min(value - bound for value, bound in zip(values, upper_bounds))
    high = max(values)
    for _ in range(80):
        offset = (low + high) / 2
        total = math.fsum(
            min(bound, max(0.0, value - offset))
            for value, bound in zip(values, upper_bounds)
        )
        if total > 1:
            low = offset
        else:
            high = offset

    shares = [
        min(bound, max(0.0, value - high)) for value, bound in zip(values, upper_bounds)
    ]
    remainder = 1.0 - math.fsum(shares)
    for index, bound in enumerate(upper_bounds):
        adjustment = (
            min(remainder, bound - shares[index])
            if remainder > 0
            else max(remainder, -shares[index])
        )
        shares[index] += adjustment
        remainder -= adjustment
        if abs(remainder) <= 1e-12:
            break
    if abs(remainder) > 1e-9:
        raise ValueError("Could not normalize shares within the per-well rate caps.")
    return shares


def decode_shares(
    vector: dict[str, float],
    keys: list[tuple[str, str]],
    payload: dict[str, Any],
    caps: dict[tuple[str, str], float],
) -> dict[str, dict[str, float]]:
    by_id = dict(zip(keys, (vector[key(month, node)] for month, node in keys)))
    result: dict[str, dict[str, float]] = {}
    for month in sorted(payload["monthly_shares"]):
        shares: dict[str, float] = {}
        for wells in (payload["warm_wells"], payload["cold_wells"]):
            projected = project_capped_simplex(
                [by_id[(month, well["node_id"])] for well in wells],
                [caps[(month, well["node_id"])] for well in wells],
            )
            shares.update(
                (well["node_id"], share) for well, share in zip(wells, projected)
            )
        result[month] = shares
    return result


def key(month: str, node_id: str) -> str:
    return f"monthly_shares#{month}#{node_id}"


def evaluate_candidates(
    candidates: list[dict[str, Any]],
    evaluator: ObjectiveEvaluator | None,
    worker_count: int,
    generation: int,
    generation_count: int,
    *,
    control_vectors: list[dict[str, float]] | None = None,
) -> list[float]:
    logger.info(
        "Generation {}/{}: evaluating {} candidate(s) with {} worker(s).",
        generation,
        generation_count,
        len(candidates),
        worker_count,
    )
    if evaluator is None:
        vectors = (
            control_vectors if control_vectors is not None else [{} for _ in candidates]
        )
        response = SimulationService.process_request(
            {
                "simulation_cases": [
                    {
                        "epanet_candidate": candidate,
                        "control_vector": vector,
                        "results": {},
                    }
                    for candidate, vector in zip(candidates, vectors, strict=True)
                ]
            }
        )
        scores = []
        for case, vector in zip(response.simulation_cases, vectors, strict=True):
            if case.control_vector != vector or "net_heat_gj" not in case.results:
                raise RuntimeError(
                    "Simulation service returned an invalid EPANET result."
                )
            scores.append(case.results["net_heat_gj"])
        return scores

    scores = [0.0] * len(candidates)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(evaluator, candidate): index
            for index, candidate in enumerate(candidates)
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            scores[futures[future]] = future.result()
            logger.info(
                "Generation {}/{}: candidate {}/{} completed.",
                generation,
                generation_count,
                completed,
                len(candidates),
            )
    return scores


def evaluate_baseline(
    payload: dict[str, Any], evaluator: ObjectiveEvaluator | None
) -> dict[str, float]:
    logger.info("Evaluation mode: evaluating the baseline candidate.")
    scores = evaluate_candidates(
        [{**payload, "monthly_shares": payload["monthly_shares"]}],
        evaluator,
        worker_count=1,
        generation=1,
        generation_count=1,
    )
    if not math.isfinite(scores[0]):
        raise ValueError("EPANET returned a non-finite net_heat_gj objective.")
    return {"net_heat_gj": scores[0]}


def initial_population(
    payload: dict[str, Any],
    keys: list[tuple[str, str]],
    boundaries: dict[str, Boundaries],
    settings: OptimizationSettings,
) -> list[dict[str, float]]:
    initial_vector = {
        key(month, node_id): payload["monthly_shares"][month][node_id]
        for month, node_id in keys
    }
    rng = np.random.default_rng(settings.seed)
    variable_names = [key(month, node_id) for month, node_id in keys]
    return [initial_vector] + [
        {name: float(rng.uniform(0.0, boundaries[name].ub)) for name in variable_names}
        for _ in range(settings.population_size - 1)
    ]


def evaluate_generation(
    control_vectors: list[dict[str, float]],
    payload: dict[str, Any],
    keys: list[tuple[str, str]],
    caps: dict[tuple[str, str], float],
    evaluator: ObjectiveEvaluator | None,
    settings: OptimizationSettings,
    generation: int,
) -> list[float]:
    candidate_payloads = [
        {**payload, "monthly_shares": decode_shares(vector, keys, payload, caps)}
        for vector in control_vectors
    ]
    scores = evaluate_candidates(
        candidate_payloads,
        evaluator,
        settings.worker_count,
        generation,
        settings.max_generations,
        control_vectors=control_vectors,
    )
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("EPANET returned a non-finite net_heat_gj objective.")
    return scores


def update_population(
    updater: SolutionUpdaterService,
    control_vectors: list[dict[str, float]],
    scores: list[float],
    boundaries: dict[str, Boundaries],
) -> list[dict[str, float]]:
    response = updater.process_request(
        {
            "solution_candidates": [
                {
                    "control_vector": {"items": vector},
                    "cost_function_results": {"values": {"net_heat_gj": score}},
                }
                for vector, score in zip(control_vectors, scores)
            ],
            "optimization_constrains": {
                "boundaries": {
                    name: boundary.model_dump() for name, boundary in boundaries.items()
                },
                "linear_inequalities": None,
            },
        }
    )
    return [solution.items for solution in response.next_iter_solutions]


def write_results(results: dict[str, float], output_path: Path) -> None:
    write_json(results, output_path)
    logger.info("Wrote objective results to {}.", output_path)
    if "gross_heat_gj" in results:
        logger.success("Gross heat: {:.6f} GJ", results["gross_heat_gj"])
    if "gross_cooling_gj" in results:
        logger.success("Gross cooling: {:.6f} GJ", results["gross_cooling_gj"])
    logger.success(
        "EpanetConnector: Type:net_heat_gj, Value:{:.12f}", results["net_heat_gj"]
    )


def write_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)
        stream.write("\n")
