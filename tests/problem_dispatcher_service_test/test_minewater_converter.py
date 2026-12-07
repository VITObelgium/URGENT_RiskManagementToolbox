import copy
from datetime import date
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


EXAMPLE_DIR = Path(__file__).resolve().parents[2] / "examples" / "epanet"
MODEL_DIR = EXAMPLE_DIR / "simple_model"
sys.path.insert(0, str(EXAMPLE_DIR))
try:
    spec = importlib.util.spec_from_file_location(
        "convert_minewater", EXAMPLE_DIR / "convert_minewater.py"
    )
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
finally:
    sys.path.remove(str(EXAMPLE_DIR))


class MinewaterConverterTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.model_dir = Path(self.directory.name)
        (self.model_dir / "demand.txt").write_text(
            "WARM 10 20 30\nCOLD -10 -20 -30\n", encoding="utf-8"
        )
        (self.model_dir / "optimization-simplified.inp").write_text(
            "[JUNCTIONS]\n"
            "W1 0 1 W1_FLOW\nW2 0 1 W2_FLOW\nC1 0 1 C1_FLOW\n"
            "[PATTERNS]\nW1_FLOW 1\nW2_FLOW 1\nC1_FLOW 1\n"
            "[TIMES]\nDuration 72:00:00\nPattern Timestep 24:00:00\n"
            "[OPTIONS]\nUnits CMH\n",
            encoding="utf-8",
        )
        self.problem = {
            "minewater": {
                "global_demand": {
                    "path": "demand.txt",
                    "warm_series": "WARM",
                    "cold_series": "COLD",
                },
                "warm_wells": [self.well("W1", 1), self.well("W2", 3)],
                "cold_wells": [self.well("C1", 1)],
            }
        }

    @staticmethod
    def well(node, weight):
        return {
            "node_id": node,
            "flow_pattern_id": f"{node}_FLOW",
            "max_production_rate_m3_h": 100,
            "max_injection_rate_m3_h": 100,
            "initial_share_weight": weight,
        }

    def test_baseline_expands_calendar_across_leap_day(self):
        result = converter.convert_minewater(
            self.problem, self.model_dir, date(2024, 2, 28)
        )
        self.assertEqual(result["month_for_day"], ["2024-02", "2024-02", "2024-03"])
        self.assertEqual(
            result["monthly_shares"]["2024-02"], {"W1": 0.25, "W2": 0.75, "C1": 1.0}
        )
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_explicit_candidate_shares_are_preserved(self):
        shares = {
            "2024-02": {"W1": 0.4, "W2": 0.6, "C1": 1.0},
            "2024-03": {"W1": 0.9, "W2": 0.1, "C1": 1.0},
        }
        result = converter.convert_minewater(
            self.problem, self.model_dir, date(2024, 2, 28), shares
        )
        self.assertEqual(result["monthly_shares"], shares)

    def test_calendar_months_are_distinct_across_years(self):
        result = converter.convert_minewater(
            self.problem, self.model_dir, date(2024, 12, 31)
        )
        self.assertEqual(result["month_for_day"], ["2024-12", "2025-01", "2025-01"])
        self.assertEqual(set(result["monthly_shares"]), {"2024-12", "2025-01"})

    def test_command_writes_formatted_json(self):
        config = self.model_dir / "problem.json"
        config.write_text(json.dumps(self.problem), encoding="utf-8")
        output = io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["convert_minewater.py", str(config), "--start-date", "2024-02-28"],
            ),
            patch.object(sys, "stdout", output),
        ):
            self.assertEqual(converter.main(), 0)
        self.assertIn('\n  "warm_wells": [\n', output.getvalue())
        self.assertEqual(json.loads(output.getvalue())["month_for_day"][0], "2024-02")

    def test_rejects_missing_month_and_exceeded_cap(self):
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            converter.convert_minewater(
                self.problem, self.model_dir, date(2024, 2, 28), {}
            )
        problem = copy.deepcopy(self.problem)
        problem["minewater"]["warm_wells"][1]["max_production_rate_m3_h"] = 20
        with self.assertRaisesRegex(ValueError, "exceeds its cap"):
            converter.convert_minewater(problem, self.model_dir, date(2024, 2, 28))

    def test_rejects_invalid_weights_and_external_demand(self):
        problem = copy.deepcopy(self.problem)
        problem["minewater"]["warm_wells"][0]["initial_share_weight"] = float("nan")
        with self.assertRaisesRegex(ValueError, "weights"):
            converter.convert_minewater(problem, self.model_dir, date(2024, 2, 28))
        problem = copy.deepcopy(self.problem)
        problem["minewater"]["global_demand"]["path"] = "../demand.txt"
        with self.assertRaisesRegex(ValueError, "relative"):
            converter.convert_minewater(problem, self.model_dir, date(2024, 2, 28))

    def test_example_payload_is_accepted_by_model_entry_point(self):
        sys.path.insert(0, str(EXAMPLE_DIR))
        try:
            spec = importlib.util.spec_from_file_location(
                "minewater_main", EXAMPLE_DIR / "main.py"
            )
            model = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(model)
        finally:
            sys.path.remove(str(EXAMPLE_DIR))
        problem = json.loads(
            (MODEL_DIR / "optimization-simplified.json").read_text(encoding="utf-8")
        )
        payload = converter.convert_minewater(problem, MODEL_DIR, date(2024, 1, 1))
        payload_path = self.model_dir / "candidate.json"
        payload_path.write_text(json.dumps(payload), encoding="utf-8")
        expected = model.HeatEnergy(10, 3)
        with (
            patch.object(model.shutil, "which", return_value="/usr/bin/runepanet"),
            patch.object(model, "_run_epanet") as run_epanet,
            patch.object(model, "calculate_heat_energy", return_value=expected),
        ):
            result = model.evaluate_candidate(payload_path)
        self.assertEqual(result.net_heat_gj, 7)
        run_epanet.assert_called_once()


if __name__ == "__main__":
    unittest.main()
