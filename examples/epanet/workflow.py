"""Run the minewater example through candidate generation, PSO, and EPANET."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import date
from pathlib import Path
import sys
from typing import Any

import grpc
from loguru import logger

MODEL_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = MODEL_DIR.parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(MODEL_DIR))

from common import OptimizationStrategy  # noqa: E402
from common.models import RunMode  # noqa: E402
from services.shared import Boundaries  # noqa: E402
from services.solution_updater_service import (  # noqa: E402
    OptimizationEngine,
    SolutionUpdaterService,
)

from convert_minewater import convert_minewater  # noqa: E402
import workflow_helpers as helpers  # noqa: E402


def run_workflow(
    config_path: Path,
    start_date: date,
    evaluator: helpers.ObjectiveEvaluator | None = None,
    output_path: Path | None = None,
    candidate_output_path: Path | None = None,
) -> dict[str, Any]:
    """Run evaluation or PSO using the simulation service and EPANET workers."""
    config_path, result_path, candidate_path = helpers.output_paths(
        config_path, MODEL_DIR, output_path, candidate_output_path
    )
    model_dir = config_path.parent
    problem = helpers.load_problem(config_path)

    logger.info("Building baseline candidate and validating the EPANET inputs.")
    payload = convert_minewater(problem, model_dir, start_date)
    helpers.write_json(payload, candidate_path)
    logger.info("Wrote converted candidate payload to {}.", candidate_path)
    caps = helpers.share_caps(payload, model_dir)
    keys = helpers.variable_keys(payload)
    objectives = problem.get("optimization_parameters", {}).get("objectives") or {}
    if set(objectives) != {"net_heat_gj"}:
        raise ValueError("The workflow supports only the net_heat_gj objective.")
    strategy = OptimizationStrategy(objectives["net_heat_gj"])
    run_mode = RunMode(problem.get("run_mode", RunMode.Optimization.value))
    settings = (
        helpers.optimization_settings(problem)
        if run_mode == RunMode.Optimization
        else None
    )
    workers = (
        helpers.simulation_workers(
            problem,
            settings.worker_count if settings is not None else 1,
            helpers.model_archive(payload, MODEL_DIR, model_dir),
        )
        if evaluator is None
        else nullcontext()
    )
    with workers:
        if settings is None:
            results = helpers.evaluate_baseline(payload, evaluator)
        else:
            results = run_optimization(
                settings, payload, keys, caps, strategy, evaluator
            )

    helpers.write_results(results, result_path)
    return results


def run_optimization(
    settings: helpers.OptimizationSettings,
    payload: dict[str, Any],
    keys: list[tuple[str, str]],
    caps: dict[tuple[str, str], float],
    strategy: OptimizationStrategy,
    evaluator: helpers.ObjectiveEvaluator | None,
) -> dict[str, float]:
    logger.info(
        "Starting PSO optimization: population={}, max generations={}, workers={}.",
        settings.population_size,
        settings.max_generations,
        settings.worker_count,
    )

    boundaries = {
        helpers.key(month, node_id): Boundaries(lb=0.0, ub=caps[(month, node_id)])
        for month, node_id in keys
    }
    updater = SolutionUpdaterService(
        optimization_engine=OptimizationEngine.PSO,
        max_generations=settings.max_generations,
        max_stall_generations=settings.max_stall_generations,
        objectives={"net_heat_gj": strategy},
        seed=settings.seed,
    )
    control_vectors = helpers.initial_population(payload, keys, boundaries, settings)
    while updater.loop_controller.running():
        scores = helpers.evaluate_generation(
            control_vectors,
            payload,
            keys,
            caps,
            evaluator,
            settings,
            updater.loop_controller.current_generation + 1,
        )
        control_vectors = helpers.update_population(
            updater, control_vectors, scores, boundaries
        )
        updater.loop_controller.increment_generation()

    logger.info("Optimization complete; collecting the best objective result.")
    results = updater.global_best_result_descriptive
    if not isinstance(results, dict):
        raise ValueError("The minewater workflow expected a single-objective result.")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Problem JSON in this model directory"
    )
    parser.add_argument(
        "--start-date",
        required=True,
        type=date.fromisoformat,
        help="First day of the global demand schedule (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Results JSON path (default: optimization-results.json beside the config)",
    )
    parser.add_argument(
        "--candidate-output",
        type=Path,
        help="Converted baseline candidate JSON path (default: minewater-candidate.json beside the config)",
    )
    args = parser.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="INFO", format=helpers.LOG_FORMAT)
    try:
        run_workflow(
            args.config,
            args.start_date,
            output_path=args.output,
            candidate_output_path=args.candidate_output,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Minewater workflow failed: {exc}\n")
    except grpc.RpcError as exc:
        parser.exit(1, f"Minewater simulation service failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
