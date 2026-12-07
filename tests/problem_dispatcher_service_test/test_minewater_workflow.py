from datetime import date
import json
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

from loguru import logger
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[2] / "examples" / "epanet"
MODEL_DIR = EXAMPLE_DIR / "simple_model"
sys.path.insert(0, str(EXAMPLE_DIR))
try:
    import workflow
    import workflow_helpers
finally:
    sys.path.remove(str(EXAMPLE_DIR))


@pytest.mark.skipif(shutil.which("runepanet") is None, reason="requires runepanet")
def test_workflow_runs_epanet_on_the_simulation_cluster(tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for filename in ("main.py", "epanet_input.py", "heat.py"):
        shutil.copyfile(EXAMPLE_DIR / filename, tmp_path / filename)
    template = MODEL_DIR / "optimization-simplified.inp"
    (model_dir / template.name).write_text(
        template.read_text(encoding="utf-8").replace(
            "Duration 219144:00:00", "Duration 24:00:00"
        ),
        encoding="utf-8",
    )
    problem = json.loads(
        (MODEL_DIR / "optimization-simplified.json").read_text(encoding="utf-8")
    )
    demand = problem["minewater"]["global_demand"]
    rates = workflow_helpers.read_global_demand(
        MODEL_DIR / demand["path"],
        warm_series=demand["warm_series"],
        cold_series=demand["cold_series"],
    )
    (model_dir / demand["path"]).write_text(
        f"{demand['warm_series']} {rates.warm_m3_h[0]}\n"
        f"{demand['cold_series']} {rates.cold_m3_h[0]}\n",
        encoding="utf-8",
    )
    problem["optimization_parameters"].update(population_size=3, max_generations=1)
    config_path = model_dir / "problem.json"
    config_path.write_text(json.dumps(problem), encoding="utf-8")

    monkeypatch.setattr(workflow, "MODEL_DIR", tmp_path)
    converter_module = sys.modules[workflow.convert_minewater.__module__]
    monkeypatch.setattr(converter_module, "MODEL_ROOT", tmp_path)
    monkeypatch.setenv("URGENT_RUN_ID", f"epanet-test-{uuid4().hex}")
    monkeypatch.delenv("SIM_MODEL_DIR", raising=False)
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        monkeypatch.setenv("SERVER_PORT", str(sock.getsockname()[1]))

    result = workflow.run_workflow(config_path, date(2024, 1, 1))
    assert set(result) == {"net_heat_gj"}
    assert result["net_heat_gj"] > 0
    assert result == json.loads(
        (model_dir / "optimization-results.json").read_text(encoding="utf-8")
    )


class MinewaterWorkflowTest(unittest.TestCase):
    def test_projects_weights_to_capped_unit_simplex(self):
        shares = workflow_helpers.project_capped_simplex(
            [0.9, 0.6, 0.1],
            [0.4, 0.8, 0.8],
        )

        self.assertAlmostEqual(sum(shares), 1.0)
        self.assertLessEqual(shares[0], 0.4)
        self.assertTrue(all(share >= 0 for share in shares))

    def test_projects_reject_infeasible_caps(self):
        with self.assertRaisesRegex(ValueError, "cannot accommodate"):
            workflow_helpers.project_capped_simplex([0.3, 0.3], [0.4, 0.4])

    def test_candidate_results_preserve_input_order(self):
        second_started = threading.Event()

        def score(payload):
            if payload["index"] == 0:
                self.assertTrue(second_started.wait(timeout=5))
            else:
                second_started.set()
            return float(payload["index"])

        results = workflow_helpers.evaluate_candidates(
            [{"index": 0}, {"index": 1}], score, 2, 1, 1
        )
        self.assertEqual(results, [0.0, 1.0])

    def test_evaluation_rejects_nonfinite_result(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            workflow_helpers.evaluate_baseline(
                {"monthly_shares": {}}, lambda _: float("nan")
            )

    def test_loguru_progress_and_optional_result_diagnostics(self):
        messages = []
        sink = logger.add(messages.append, format="{message}", level="INFO")
        try:
            workflow_helpers.evaluate_candidates(
                [{"index": 1}], lambda candidate: candidate["index"], 1, 2, 3
            )
            with tempfile.TemporaryDirectory() as directory:
                workflow_helpers.write_results(
                    {
                        "net_heat_gj": 3.0,
                        "gross_heat_gj": 5.0,
                        "gross_cooling_gj": 2.0,
                    },
                    Path(directory) / "results.json",
                )
        finally:
            logger.remove(sink)
        output = "".join(messages)
        self.assertIn(
            "Generation 2/3: evaluating 1 candidate(s) with 1 worker(s).", output
        )
        self.assertIn("Generation 2/3: candidate 1/1 completed.", output)
        self.assertIn("Gross heat: 5.000000 GJ", output)
        self.assertIn("Gross cooling: 2.000000 GJ", output)
        self.assertIn("Type:net_heat_gj, Value:3.000000000000", output)

    def test_log_format_aligns_module_line_and_level(self):
        messages = []
        sink = logger.add(messages.append, format=workflow_helpers.LOG_FORMAT)
        try:
            workflow_helpers.evaluate_candidates(
                [{"index": 1}], lambda candidate: candidate["index"], 1, 2, 3
            )
            logger.success("Another message")
        finally:
            logger.remove(sink)

        lines = [str(message) for message in messages]
        self.assertEqual(len(lines), 3)
        message_start = lines[0].index("Generation")
        self.assertEqual(lines[1].index("Generation"), message_start)
        self.assertEqual(lines[2].index("Another message"), message_start)

    def test_log_format_supports_color_and_plain_output(self):
        colored = []
        plain = []
        colored_sink = logger.add(
            colored.append, format=workflow_helpers.LOG_FORMAT, colorize=True
        )
        plain_sink = logger.add(
            plain.append, format=workflow_helpers.LOG_FORMAT, colorize=False
        )
        try:
            logger.success("Color test")
        finally:
            logger.remove(colored_sink)
            logger.remove(plain_sink)
        self.assertIn("\x1b[", str(colored[0]))
        self.assertNotIn("\x1b[", str(plain[0]))
        self.assertIn("Color test", str(plain[0]))

    def test_example_workflow_optimizes_and_returns_feasible_shares(self):
        config_path = MODEL_DIR / "optimization-simplified.json"
        problem = json.loads(config_path.read_text(encoding="utf-8"))
        baseline = workflow.convert_minewater(problem, MODEL_DIR, date(2024, 1, 1))
        caps = workflow_helpers.share_caps(baseline, MODEL_DIR)
        expected_months = None

        def score(payload):
            nonlocal expected_months
            expected_months = set(payload["monthly_shares"])
            for month, shares in payload["monthly_shares"].items():
                for group in ("warm_wells", "cold_wells"):
                    wells = payload[group]
                    self.assertAlmostEqual(
                        sum(shares[well["node_id"]] for well in wells), 1.0
                    )
                    for well in wells:
                        self.assertLessEqual(
                            shares[well["node_id"]],
                            caps[(month, well["node_id"])] + 1e-9,
                        )
            return sum(
                shares["HLH-GT-03-01"] - shares["HLN3-1"]
                for shares in payload["monthly_shares"].values()
            )

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            output_path = output_dir / "results.json"
            candidate_path = output_dir / "candidate.json"
            result = workflow.run_workflow(
                config_path,
                date(2024, 1, 1),
                score,
                output_path,
                candidate_path,
            )
            written_results = json.loads(output_path.read_text(encoding="utf-8"))
            converted_candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
            expected_candidate = workflow.convert_minewater(
                json.loads(config_path.read_text(encoding="utf-8")),
                MODEL_DIR,
                date(2024, 1, 1),
            )

        self.assertEqual(result, written_results)
        self.assertEqual(set(result), {"net_heat_gj"})
        self.assertTrue(expected_months)
        self.assertEqual(
            set(converted_candidate),
            {
                "model_dir",
                "epanet_template",
                "warm_wells",
                "cold_wells",
                "global_demand",
                "month_for_day",
                "monthly_shares",
            },
        )
        self.assertEqual(converted_candidate, expected_candidate)
        self.assertEqual(set(converted_candidate["monthly_shares"]), expected_months)

    def test_evaluation_saves_baseline_and_results(self):
        source = MODEL_DIR / "optimization-simplified.json"
        problem = json.loads(source.read_text(encoding="utf-8"))
        problem["run_mode"] = "evaluation"
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            config = output_dir / "problem.json"
            config.write_text(json.dumps(problem), encoding="utf-8")
            with (
                patch.object(workflow, "MODEL_DIR", output_dir),
                patch.object(
                    workflow,
                    "convert_minewater",
                    return_value={
                        "monthly_shares": {"2024-01": {"W": 1.0, "C": 1.0}},
                        "warm_wells": [{"node_id": "W"}],
                        "cold_wells": [{"node_id": "C"}],
                    },
                ) as converter,
                patch.object(workflow_helpers, "share_caps", return_value={}),
            ):
                result = workflow.run_workflow(config, date(2024, 1, 1), lambda _: 42)

            self.assertEqual(result, {"net_heat_gj": 42})
            self.assertEqual(
                json.loads((output_dir / "minewater-candidate.json").read_text()),
                converter.return_value,
            )
            self.assertEqual(
                json.loads((output_dir / "optimization-results.json").read_text()),
                result,
            )

    def test_rejects_colliding_output_paths(self):
        config = MODEL_DIR / "optimization-simplified.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "same.json"
            with self.assertRaisesRegex(ValueError, "different file paths"):
                workflow.run_workflow(
                    config,
                    date(2024, 1, 1),
                    output_path=output,
                    candidate_output_path=output,
                )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
