"""Convert a minewater problem definition into an EPANET candidate payload."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

from epanet_input import WellControl, read_global_demand, write_candidate_input

MODEL_ROOT = Path(__file__).resolve().parent


def _template_path(model_dir: Path) -> Path:
    templates = sorted(model_dir.glob("*.inp"))
    if len(templates) != 1:
        raise ValueError(
            f"Expected exactly one EPANET .inp template in {model_dir}, found {len(templates)}."
        )
    return templates[0]


def convert_minewater(
    problem: dict[str, Any],
    model_dir: Path,
    start_date: date,
    monthly_shares: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Build and validate the JSON payload consumed by the model's main.py.

    With no candidate shares, normalized initial weights define the baseline.
    Explicit candidate shares must cover every year-month in the schedule.
    Demand paths are relative to the model directory, including in the output.
    """
    minewater = problem["minewater"]
    demand_config = minewater["global_demand"]
    demand_path = Path(demand_config["path"])
    model_dir = model_dir.resolve()
    if demand_path.is_absolute() or not (model_dir / demand_path).resolve().is_relative_to(
        model_dir
    ):
        raise ValueError("The demand path must be relative to the model directory.")

    demand = read_global_demand(
        model_dir / demand_path,
        warm_series=demand_config["warm_series"],
        cold_series=demand_config["cold_series"],
    )
    month_for_day = [
        (start_date + timedelta(days=day)).isoformat()[:7]
        for day in range(len(demand.warm_m3_h))
    ]
    warm_wells = minewater["warm_wells"]
    cold_wells = minewater["cold_wells"]

    if monthly_shares is None:
        baseline = {}
        for group in (warm_wells, cold_wells):
            weights = [well["initial_share_weight"] for well in group]
            if not weights or any(
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or weight < 0
                for weight in weights
            ):
                raise ValueError("Initial share weights must be finite and nonnegative.")
            total = math.fsum(weights)
            if total <= 0:
                raise ValueError("Each well group needs a positive total initial weight.")
            baseline.update(
                (well["node_id"], weight / total)
                for well, weight in zip(group, weights)
            )
        monthly_shares = {month: baseline.copy() for month in month_for_day}

    def controls(wells: list[dict[str, Any]]) -> list[WellControl]:
        return [
            WellControl(
                node_id=well["node_id"],
                flow_pattern_id=well["flow_pattern_id"],
                max_production_rate_m3_h=well["max_production_rate_m3_h"],
                max_injection_rate_m3_h=well["max_injection_rate_m3_h"],
            )
            for well in wells
        ]

    template = _template_path(model_dir)
    # Use the same validation as the worker, including template and rate checks.
    with TemporaryDirectory(prefix="minewater-validation-") as directory:
        write_candidate_input(
            template,
            Path(directory) / "candidate.inp",
            warm_wells=controls(warm_wells),
            cold_wells=controls(cold_wells),
            daily_demand=demand,
            month_for_day=month_for_day,
            monthly_shares=monthly_shares,
        )

    try:
        relative_model_dir = model_dir.relative_to(MODEL_ROOT)
    except ValueError:
        relative_model_dir = Path(".")

    return {
        "model_dir": str(relative_model_dir),
        "epanet_template": template.name,
        "warm_wells": warm_wells,
        "cold_wells": cold_wells,
        "global_demand": demand_config,
        "month_for_day": month_for_day,
        "monthly_shares": monthly_shares,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Problem JSON in the model directory")
    parser.add_argument(
        "--start-date", required=True, type=date.fromisoformat, help="First day (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--monthly-shares",
        type=Path,
        help="Optional JSON object mapping year-months to well shares",
    )
    args = parser.parse_args()
    try:
        with args.config.open(encoding="utf-8-sig") as stream:
            problem = json.load(stream)
        shares = None
        if args.monthly_shares is not None:
            with args.monthly_shares.open(encoding="utf-8-sig") as stream:
                shares = json.load(stream)
        payload = convert_minewater(problem, args.config.parent, args.start_date, shares)
        json.dump(payload, sys.stdout, allow_nan=False, indent=2)
        print()
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.exit(1, f"Minewater conversion failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
