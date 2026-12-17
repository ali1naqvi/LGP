import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.run import mutation_control as control

ROOT = Path(__file__).resolve().parents[1]


class MutationControls(unittest.TestCase):
    def test_coverage(self):
        expected = set(itertools.product(control.ENVIRONMENTS, control.SETTINGS, range(1, 21)))
        self.assertEqual(expected, {control.assignment(i) for i in range(1, 301)})
        for index in (0, 301):
            with self.assertRaises(ValueError):
                control.assignment(index)

    def test_submission_and_stale_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "configs").symlink_to(ROOT / "configs")
            scripts = root / "scripts/run"
            scripts.mkdir(parents=True)
            (scripts / "mutation_control.py").write_text(
                "import os, sys\nassert os.environ['SLURM_CPUS_PER_TASK'] == '1'\n"
                "assert 'SLURM_TRES_PER_TASK' not in os.environ\n"
                "assert 'SLURM_MEM_PER_NODE' not in os.environ\n"
                "assert os.environ['SLURM_MEM_PER_CPU'] == '6144'\n"
                "assert sys.argv == ['mutation_control.py', '300']\n")
            binary = root / "build/release/experiments/TPGExperimentMPI"
            binary.parent.mkdir(parents=True)
            binary.write_text("old executable")
            binary.chmod(0o755)
            env = dict(os.environ, SLURM_SUBMIT_DIR=folder, SLURM_ARRAY_JOB_ID="11",
                       SLURM_ARRAY_TASK_ID="300", SLURM_MEM_PER_NODE="16384",
                       SLURM_MEM_PER_CPU="6144", SLURM_CPUS_PER_TASK="1", SLURM_TRES_PER_TASK="cpu=4")
            command = ["bash", str(ROOT / "scripts/run/rerun-mutation-controls.slurm")]
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("lacks founder verification", result.stderr)
            binary.write_text("verify_mutation_condition")
            env["SLURM_JOB_ID"] = "11"
            subprocess.run(command, env=env, capture_output=True, check=True)
            batch = root / "experiments/verified_mutation_controls/11"
            self.assertTrue((batch / "SHA256SUMS").exists())
            self.assertFalse((batch / "smoke").exists())
            (batch / "TPGExperimentMPI").write_text("changed")
            self.assertNotEqual(subprocess.run(command, env=env, capture_output=True).returncode, 0)

    def test_direct_runs_and_damaged_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for env in control.ENVIRONMENTS:
                shutil.copy(ROOT / "configs" / f"{env}_execution_modified_rates.yaml", root)

            def simulate(command, cwd, stdout, **kwargs):
                variant = command[-1].split("=")[1]
                seed = int(command[-2].split("=")[1])
                config = (cwd / "parameters.yaml").read_text()
                key, value = control.SETTINGS[variant]
                self.assertIn(f"  {key}: {value}\n", config)
                self.assertIn(f"  seed_tpg: {seed}\n", config)
                order = dict(rotation_1="5234", rotation_2="4523", rotation_3="3452").get(variant, "2345")
                random = variant == "randomized_per_individual"
                stdout.write(f"VERIFIED_MUTATION {variant} seed={seed} founders=1000 "
                             f"orders={24 if random else 1} first_order={order} distinct_S2=1\n")
                logs = cwd / "logs/selection"
                logs.mkdir()
                header = "generation" + "".join(",elite_avg_start_rate_" + op for op in
                                                ("swap", "delete", "add", "mutate", "decoy"))
                rate = ",0.5" if variant == "initial_random" else ",0.1"
                end = 5000
                (logs / f"selection.{seed}.0.csv").write_text(
                    header + "\n" + "".join(f"{g}{rate * 5}\n" for g in range(end + 1)))
                tag = ":RO3254" if random else ""
                (cwd / f"checkpoints/cp.{end}.{seed}.0.rslt").write_text(f"RegisterMachine:0:SM1:SL4{tag}:op\n")

            with patch.object(control.subprocess, "run", side_effect=simulate), patch("builtins.print"):
                for index in range(1, 16):
                    control.main(root, index)
                control.main(root, 300)
                with self.assertRaises(FileExistsError):
                    control.main(root, 300)
            run = root / "full/changed_mutation_order/acrobot/randomized_per_individual/seed_1"
            (run / "checkpoints/cp.5000.1.0.rslt").write_text("RegisterMachine:0:SM1:SL4:op\n")
            with self.assertRaisesRegex(ValueError, "inherited order"):
                control.verify(run, "randomized_per_individual", 1, 5000)
            run = root / "full/classic_control_evolved_constants/acrobot/initial_random/seed_1"
            log = run / "logs/selection/selection.1.0.csv"
            log.write_text(log.read_text().replace("0.5", "0.1"))
            with self.assertRaisesRegex(ValueError, "initial swap"):
                control.verify(run, "initial_random", 1, 5000)


if __name__ == "__main__":
    unittest.main()
