import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
import stable_endpoint as assay


class NeutralityPreflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.worker = self.root / "worker"
        self.worker.write_text("worker")
        self.variant = assay.VARIANTS[0]
        (self.root / "configs").mkdir()
        for variant in assay.VARIANTS:
            (self.root / "configs" / (variant + ".yaml")).write_text("config")
        for ctx in [patch.object(assay, "ROOT", self.root),
                    patch.object(assay, "build", return_value=self.worker),
                    redirect_stdout(io.StringIO())]:
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def checkpoint(self, generation, seed):
        path = assay.checkpoint(self.variant, seed, generation)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"seed_tpg:{seed}\nseed_aux:42\nt:{generation}\n"
                        + "team:1\nRegisterMachine:1\n" * 1000 + "end\n")
        return path

    def test_inventory_and_smoke_before_submission(self):
        self.checkpoint(0, 3)
        self.checkpoint(0, 4).write_text("seed_tpg:4\nseed_aux:42\nt:0\ntruncated")
        self.checkpoint(0, 5).rename(assay.checkpoint(self.variant, 6, 0))
        self.checkpoint(2500, 7)
        self.checkpoint(5000, 9)
        events = []
        def run(*args):
            events.append(("test", args[4], args[3]))
            return "1", {"point": [2]}
        with patch.object(assay, "stream_parent", side_effect=run), patch.object(
                assay, "submit", side_effect=lambda out, jobs: events.append(sorted(jobs))):
            assay.preflight(self.out, launch=True)
        self.assertEqual(events, [("test", 0, 3)] * 2 + [("test", 5000, 9)] * 2
                         + [[0, 2500, 5000]])
        with (self.out / "checkpoint_inventory.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 51 * 3 * 20)
        self.assertEqual(rows[3]["status"], "incomplete checkpoint")
        self.assertIn("incorrect seed", rows[5]["status"])
        manifest = json.loads((self.out / "gen_0/manifest.json").read_text())
        self.assertEqual(list(manifest["cohorts"][self.variant]["seeds"]), ["3"])
        self.assertEqual(manifest["edits_per_operator"], 50)

    def test_no_submission_on_failure(self):
        with patch.object(assay, "submit") as submit:
            with self.assertRaisesRegex(ValueError, "No usable"):
                assay.preflight(self.out, [0], launch=True)
            self.checkpoint(0, 2)
            with patch.object(assay, "stream_parent", side_effect=[("1", {}), ("2", {})]):
                with self.assertRaisesRegex(ValueError, "Non-reproducible"):
                    assay.preflight(self.out, [0], launch=True)
            submit.assert_not_called()

    def test_one_array_for_all_generations(self):
        jobs = {v: {"seeds": {str(i): "hash" for i in range(1, 21)}} for v in assay.VARIANTS}
        with patch.object(assay.subprocess, "check_output", return_value="123;cluster") as array, \
             patch.object(assay.subprocess, "run") as summary:
            assay.submit(self.out, {g: jobs for g in range(0, 5001, 100)})
        array.assert_called_once()
        self.assertIn("--array=" + ",".join(map(str, range(60))) + "%16", array.call_args.args[0])
        summary.assert_called_once()
        self.assertIn("--dependency=afterok:123", summary.call_args.args[0])

    def test_skip_missing_seed(self):
        self.checkpoint(0, 3)
        self.checkpoint(100, 4)
        with patch.object(assay, "smoke_tests"), patch.object(assay, "submit"):
            assay.preflight(self.out, [0, 100], launch=True)
        with patch.object(assay, "task") as task:
            assay.trajectory(self.out, [0, 100], 2)
            task.assert_called_once_with(self.out / "gen_0", self.variant, 3)

    def test_invalid_worker_output(self):
        row = dict(program="1", operator="point", matching_episodes="20",
                   behavior_id="0", parent_rate="0.1", delta_fitness="0")
        for field, value in (("parent_rate", "nan"), ("matching_episodes", "21"),
                             ("behavior_id", "1"), ("delta_fitness", "inf")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                assay.summarize_edits([{**row, field: value}], {}, {"edits_per_operator": 1}, "probe")


if __name__ == "__main__":
    unittest.main()
