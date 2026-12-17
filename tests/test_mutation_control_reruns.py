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
    def test_coverage_and_gate(self):
        expected = set(itertools.product(control.ENVIRONMENTS, control.SETTINGS, range(1, 21)))
        self.assertEqual(expected, {control.assignment("full", i) for i in range(1, 301)})
        self.assertEqual({x for x in expected if x[2] == 1},
                         {control.assignment("smoke", i) for i in range(1, 16)})
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                control.main(Path(folder), "full", 1)
        for stage, index in (("smoke", 16), ("full", 301), ("full", 0)):
            with self.assertRaises(ValueError):
                control.assignment(stage, index)

    def test_submission_and_stale_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "configs").symlink_to(ROOT / "configs")
            (root / "scripts").symlink_to(ROOT / "scripts")
            binary = root / "build/release/experiments/TPGExperimentMPI"
            binary.parent.mkdir(parents=True)
            binary.write_text("old executable")
            binary.chmod(0o755)
            for name, script in [("cmake", "exit 0"), ("sbatch", 'if env | grep -Eq "^SLURM_(MEM_PER_|CPUS_PER_TASK=|TRES_PER_TASK=)"; then exit 1; fi; echo "$@" >> calls; echo "123;cluster"')]:
                path = root / name
                path.write_text("#!/bin/bash\n" + script + "\n")
                path.chmod(0o755)
            env = dict(os.environ, SLURM_SUBMIT_DIR=folder, SLURM_JOB_ID="10", SLURM_MEM_PER_NODE="16384",
                       SLURM_CPUS_PER_TASK="4", SLURM_TRES_PER_TASK="cpu=4",
                       PATH=folder + os.pathsep + os.environ["PATH"])
            command = ["bash", str(ROOT / "scripts/run/rerun-mutation-controls.slurm")]
            result = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("lacks founder verification", result.stderr)
            binary.write_text("verify_mutation_condition")
            env["SLURM_JOB_ID"] = "11"
            subprocess.run(command, env=env, capture_output=True, check=True)
            batch = root / "experiments/verified_mutation_controls/11"
            smoke, full = (batch / "calls").read_text().splitlines()
            self.assertIn("--array=1-15%4", smoke)
            self.assertIn("--array=1-300%4", full)
            self.assertIn("--dependency=afterok:123 ", full)
            self.assertIn("--kill-on-invalid-dep=yes", full)
            self.assertTrue((batch / "SHA256SUMS").exists())

    def test_array_cpu_and_memory_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "mutation_control.py").write_text(
                "import os\nassert os.environ['SLURM_CPUS_PER_TASK'] == '1'\n"
                "assert 'SLURM_TRES_PER_TASK' not in os.environ\n"
                "assert {k: v for k, v in os.environ.items() if k.startswith('SLURM_MEM_PER_')} "
                "== {'SLURM_MEM_PER_CPU': '6144'}\n")
            (root / "SHA256SUMS").write_bytes(subprocess.check_output(
                ["sha256sum", "mutation_control.py"], cwd=root))
            env = dict(os.environ, SLURM_ARRAY_TASK_ID="1", SLURM_MEM_PER_CPU="6144",
                       SLURM_CPUS_PER_TASK="1", SLURM_TRES_PER_TASK="cpu=4",
                       SLURM_MEM_PER_NODE="16384", SLURM_MEM_PER_GPU="1024")
            for stage in ("smoke", "full"):
                subprocess.run(["bash", ROOT / "scripts/run/mutation-control-task.slurm",
                                folder, stage], env=env, check=True)

    def test_smoke_and_damaged_outputs(self):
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
                end = 2 if "  n_generations: 2\n" in config else 5000
                (logs / f"selection.{seed}.0.csv").write_text(
                    header + "\n" + "".join(f"{g}{rate * 5}\n" for g in range(end + 1)))
                tag = ":RO3254" if random else ""
                (cwd / f"checkpoints/cp.{end}.{seed}.0.rslt").write_text(f"RegisterMachine:0:SM1:SL4{tag}:op\n")

            with patch.object(control.subprocess, "run", side_effect=simulate), patch("builtins.print"):
                for index in range(1, 16):
                    control.main(root, "smoke", index)
                control.main(root, "full", 300)
                with self.assertRaises(FileExistsError):
                    control.main(root, "full", 300)
            run = root / "smoke/changed_mutation_order/acrobot/randomized_per_individual/seed_1"
            (run / "checkpoints/cp.2.1.0.rslt").write_text("RegisterMachine:0:SM1:SL4:op\n")
            with self.assertRaisesRegex(ValueError, "inherited order"):
                control.verify(run, "randomized_per_individual", 1, 2)
            run = root / "smoke/classic_control_evolved_constants/acrobot/initial_random/seed_1"
            log = run / "logs/selection/selection.1.0.csv"
            log.write_text(log.read_text().replace("0.5", "0.1"))
            with self.assertRaisesRegex(ValueError, "initial swap"):
                control.verify(run, "initial_random", 1, 2)


if __name__ == "__main__":
    unittest.main()
