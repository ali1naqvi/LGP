#!/usr/bin/env python3
"""Do observations that move more under first-link mass also move mutation rates more?

Reference rollouts are the generation-5000 champion evaluations already used for
the observation-perturbation analysis (that generation's scheduled mass, matched
episode seeds). One hundred comparison masses are drawn uniformly from [0.5, 1.5).
For each observation, the change is the root-mean-square of
(value - reference) / baseline standard deviation over matched decisions.
The mutation-rate side is the saved combined mean absolute probability change.
"""
import csv
import json
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/output/rate_sensitivity_gaussian_individual_dynamic_acrobot'
OUT = ROOT / 'experiments/output/mass_observation_alignment'
BINARY = ROOT / 'build/release/experiments/TPGExperimentMPI'
N_MASSES = 100
MASS_LOW, MASS_HIGH = 0.5, 1.5
MASS_SEED = 42
OBS_NAMES = ('theta1', 'theta2', 'theta1_dot', 'theta2_dot')


def masses():
    draw = np.random.default_rng(MASS_SEED).uniform(MASS_LOW, MASS_HIGH, N_MASSES)
    return [float(value) for value in draw]


def load_rates():
    """Mean over alphas of the combined absolute mutation-probability change."""
    grouped = defaultdict(list)
    with (SOURCE / 'combined_effect_noisy_fitness_per_seed.csv').open() as handle:
        for row in csv.DictReader(handle):
            grouped[int(row['seed']), int(row['observation'])].append(float(row['combined_mutation_effect']))
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def replay(agent, mass, trace_path):
    command = [str(BINARY), f"parameters_file={agent['config']}",
               f"seed_tpg={agent['seed']}", 'seed_aux=42',
               'start_from_checkpoint=1', 'checkpoint_in_phase=0',
               f"checkpoint_in_t={agent['generation']}", 'replay=1', 'animate=0',
               f"id_to_replay={agent['team']}", 'task_to_replay=0',
               'seed_with_episode_number=1', 'test_episode_seed_offset=20000',
               f"acrobot_n_eval_test={agent['episodes']}", 'rate_sensitivity=0',
               'replay_noise_calibrate=1', 'replay_noise_channel=-1']
    if mass is not None:
        command.append(f'acrobot_mass_min={mass:.17g}')
        command.append(f'acrobot_mass_max={mass:.17g}')
    env = {**os.environ, 'TPG': str(ROOT), 'OMP_NUM_THREADS': '1',
           'TRACE_OBSERVATIONS': str(trace_path)}
    completed = subprocess.run(command, cwd=agent['directory'], capture_output=True, text=True, env=env)
    if completed.returncode:
        raise RuntimeError(f"seed {agent['seed']} mass {mass}: {completed.stderr[-2000:]}")
    std = None
    for line in completed.stdout.splitlines():
        if line.startswith('noise_std,'):
            std = [float(value) for value in line.split(',')[1:]]
    if std is None:
        raise RuntimeError(f"seed {agent['seed']} mass {mass}: no observation SD")
    return std


def read_trace(path):
    episodes, steps, values = [], [], []
    with path.open() as handle:
        header = handle.readline().strip().split(',')
        columns = [name for name in header if name.startswith('o')]
        if columns != [f'o{i}' for i in range(4)]:
            raise ValueError(f'Unexpected observations in {path}: {header}')
        for line in handle:
            episode, step, *obs = line.split(',')
            episodes.append(int(episode))
            steps.append(int(step))
            values.append([float(item) for item in obs])
    return np.asarray(episodes), np.asarray(steps), np.asarray(values)


def population_sd(values):
    centered = values - values.mean(axis=0)
    return np.sqrt(np.mean(centered * centered, axis=0))


def matched_rms(reference, comparison, baseline_sd):
    ref_episode, ref_step, ref_values = reference
    cmp_episode, cmp_step, cmp_values = comparison
    ref_key = ref_episode.astype(np.int64) * 100000 + ref_step
    cmp_key = cmp_episode.astype(np.int64) * 100000 + cmp_step
    order = np.argsort(cmp_key)
    cmp_key, cmp_values = cmp_key[order], cmp_values[order]
    positions = np.searchsorted(cmp_key, ref_key)
    valid = positions < len(cmp_key)
    positions = np.clip(positions, 0, len(cmp_key) - 1)
    valid &= cmp_key[positions] == ref_key
    if not np.any(valid):
        raise RuntimeError('No matched decisions')
    delta = (cmp_values[positions[valid]] - ref_values[valid]) / baseline_sd
    return np.sqrt(np.mean(delta * delta, axis=0)), int(valid.sum()), int(len(ref_values))


def ranks(values):
    order = np.argsort(values, kind='mergesort')
    ranked = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranked[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranked


def spearman(left, right):
    left, right = ranks(np.asarray(left, float)), ranks(np.asarray(right, float))
    left, right = left - left.mean(), right - right.mean()
    denom = np.sqrt(np.sum(left * left) * np.sum(right * right))
    return float(np.sum(left * right) / denom) if denom else 0.0


def evaluate_seed(agent, sampled, rates):
    seed = agent['seed']
    folder = OUT / 'traces' / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    reference_path = folder / 'reference.csv'
    replay(agent, None, reference_path)
    reference = read_trace(reference_path)
    baseline_sd = population_sd(reference[2])
    stored = json.loads((SOURCE / 'fitness_rollouts_episode_returns' / f'acrobot_dynamic.seed{seed}.json').read_text())
    stored_sd = np.asarray(stored['observation_std'], float)
    if not np.allclose(baseline_sd, stored_sd, rtol=1e-6, atol=1e-8):
        raise RuntimeError(f'seed {seed}: reference SD {baseline_sd} != stored baseline {stored_sd}')
    change = np.zeros(4)
    matched = 0
    for index, mass in enumerate(sampled):
        path = folder / f'mass_{index}.csv'
        replay(agent, mass, path)
        rms, n_matched, _ = matched_rms(reference, read_trace(path), baseline_sd)
        change += rms
        matched += n_matched
        path.unlink()
    change /= len(sampled)
    reference_path.unlink()
    rate = np.array([rates[seed, observation] for observation in range(4)])
    row = dict(seed=seed, baseline_sd=baseline_sd.tolist(), mass_change=change.tolist(),
               rate_effect=rate.tolist(), mean_matched_steps=matched / len(sampled),
               spearman=spearman(change, rate))
    (OUT / f'seed_{seed}.json').write_text(json.dumps(row) + '\n')
    print(f'seed {seed}: ' + ', '.join(f'{name} {value:.3f}' for name, value in zip(OBS_NAMES, change)), flush=True)
    return row


def inference(rows):
    observed = float(np.mean([row['spearman'] for row in rows]))
    changes = np.array([row['mass_change'] for row in rows])
    effects = np.array([row['rate_effect'] for row in rows])
    generator = np.random.default_rng(0)
    null = np.empty(10000)
    for draw in range(len(null)):
        shuffled = effects.copy()
        for seed_index in range(len(rows)):
            generator.shuffle(shuffled[seed_index])
        null[draw] = np.mean([spearman(changes[i], shuffled[i]) for i in range(len(rows))])
    p_value = (1 + np.sum(null >= observed)) / (1 + len(null))
    boot = np.empty(10000)
    for draw in range(len(boot)):
        take = generator.integers(0, len(rows), len(rows))
        boot[draw] = np.mean([rows[i]['spearman'] for i in take])
    summary = dict(
        n_champions=len(rows), n_masses=N_MASSES, mass_low=MASS_LOW, mass_high=MASS_HIGH,
        mass_seed=MASS_SEED, mean_spearman=observed,
        spearman_ci95=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        one_sided_p=float(p_value),
        mean_mass_change=changes.mean(axis=0).tolist(),
        mean_rate_effect=effects.mean(axis=0).tolist(),
        observations=list(OBS_NAMES))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    agents = json.loads((SOURCE / 'agents.json').read_text())
    sampled = masses()
    (OUT / 'masses.json').write_text(json.dumps(sampled) + '\n')
    rates = load_rates()
    pending = []
    rows = []
    for agent in agents:
        path = OUT / f"seed_{agent['seed']}.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
        else:
            pending.append(agent)
    workers = min(8, max(1, len(pending)))
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows.extend(pool.map(lambda agent: evaluate_seed(agent, sampled, rates), pending))
    inference(rows)


if __name__ == '__main__':
    main()
