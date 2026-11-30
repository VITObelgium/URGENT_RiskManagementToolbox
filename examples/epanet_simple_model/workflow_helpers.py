"""Helper functions for the local minewater optimization workflow."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import numpy as np
from loguru import logger

from services.shared import Boundaries
from services.solution_updater_service import SolutionUpdaterService

from epanet_input import read_global_demand
from main import evaluate_candidate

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
    model_dir: Path,
    output_path: Path | None,
    candidate_output_path: Path | None,
) -> tuple[Path, Path, Path]:
    config_path = config_path.resolve()
    if config_path.parent != model_dir:
        raise ValueError(
            f"The problem JSON, EPANET template, and demand file must be in {model_dir}."
        )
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
    simulation_config = problem.get("simulation_config", {})
    worker_count = int(simulation_config.get("worker_count", 1))
    if worker_count < 1:
        raise ValueError("worker_count must be a positive integer.")
    timeout = int(simulation_config.get("worker_simulation_timeout_seconds", 900))
    if timeout < 1:
        raise ValueError("worker_simulation_timeout_seconds must be positive.")
    os.environ["WORKER_SIMULATION_TIMEOUT_SECONDS"] = str(timeout)
    return OptimizationSettings(
        population_size=population_size,
        max_generations=max_generations,
        max_stall_generations=max_stall_generations,
        worker_count=min(worker_count, population_size),
        seed=parameters.get("seed"),
    )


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


def evaluate_payload(payload: dict[str, Any]) -> float:
    with TemporaryDirectory(prefix="minewater-candidate-") as directory:
        candidate_path = Path(directory) / "candidate.json"
        candidate_path.write_text(
            json.dumps(payload, allow_nan=False), encoding="utf-8"
        )
        return evaluate_candidate(candidate_path).net_heat_gj


def evaluate_candidates(
    candidates: list[dict[str, Any]],
    evaluator: ObjectiveEvaluator,
    worker_count: int,
    generation: int,
    generation_count: int,
) -> list[float]:
    scores = [0.0] * len(candidates)
    logger.info(
        "Generation {}/{}: evaluating {} candidate(s) with {} worker(s).",
        generation,
        generation_count,
        len(candidates),
        worker_count,
    )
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
    payload: dict[str, Any], evaluator: ObjectiveEvaluator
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
    evaluator: ObjectiveEvaluator,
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
