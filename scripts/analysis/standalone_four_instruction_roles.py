"""Reconstruct disjoint structural instruction roles from exact endpoint checkpoints.

Run from any directory: python3 scripts/analysis/standalone_four_instruction_roles.py
No earlier-generation roles are inferred from endpoint checkpoints.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from extract_best_agent_instructions import load_instruction_definitions
from extract_generation_agent_instructions import INSTRUCTION_RE, load_parameters, output_registers
from structural_dependency_graph import engine_effective_indices

OUT = ROOT / 'output/standalone_four_instruction_roles'
TASKS = [('mountaincar_continuous', 'Mountain Car'), ('pendulum', 'Pendulum'),
         ('acrobot', 'Acrobot'), ('reacher', 'Reacher'), ('halfcheetah', 'Half-Cheetah')]
KEYS = ['structural_introns', 'action_only', 'mutation_only', 'shared']
LABELS = ['Structural introns', 'Action-only', 'Mutation-only', 'Both action and mutation']
COLORS = ['#A8BFA3', '#98B5C9', '#D6A77E', '#A491B5']
GENERATION = 5000


def read_checkpoint(path):
    # Memory constants are irrelevant to this structural dependency analysis.
    teams, programs = {}, {}
    with path.open() as handle:
        for line in handle:
            fields = line.strip().split(':')
            if fields[0] == 'team':
                teams[int(fields[1])] = [int(v) for v in fields[7:] if v]
            elif fields[0] == 'RegisterMachine':
                programs[int(fields[1])] = dict(action=int(fields[3]), memory_slots=int(fields[10]),
                                               instructions=fields[12:])
    return teams, programs


def classify(instructions, slots, definitions, params, sm):
    action_roots = output_registers(params, slots, False)
    if sm and params.get('use_all_scalar_registers', 0):
        # Match ScalarActionRegister: skip the four rate registers and the decoy.
        action_roots = {(kind, index + 5 if kind == 'S' and index >= 2 else index)
                        for kind, index in action_roots}
        action_roots = {(kind, index) for kind, index in action_roots if index < slots}
    mutation_roots = {('S', i) for i in range(2, min(6, slots))} if sm else set()
    def dependencies(roots):
        return set(engine_effective_indices(instructions, slots, definitions, roots, sm))
    action, mutation = dependencies(action_roots), dependencies(mutation_roots)
    full = dependencies(action_roots | mutation_roots)
    if full != action | mutation:
        raise ValueError('Combined dependency analysis does not equal the union')
    parts = [set(range(len(instructions))) - full, action - mutation, mutation - action, action & mutation]
    if sum(map(len, parts)) != len(instructions):
        raise ValueError('Role partition does not cover instructions exactly once')
    return np.array(list(map(len, parts)))


def write_csv(output, name, rows):
    with (output / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', action='store_true',
                        help='Plot counts for Mountain Car, Pendulum, Acrobot and regular Reacher.')
    args = parser.parse_args()
    output = ROOT / 'output/instruction_complexity' if args.counts else OUT
    tasks = TASKS[:4] if args.counts else TASKS
    output.mkdir(parents=True, exist_ok=True)
    definitions = load_instruction_definitions()
    records, coverage, summaries = [], [], []
    trajectories = []
    for env, title in tasks:
        name = env + '_execution_modified_rates' + ('_vector' if env in {'reacher', 'halfcheetah'} else '')
        if args.counts and env == 'reacher':
            name = 'reacher_execution_modified_rates_regular'
        directory = ROOT / 'experiments' / name
        config = next(p for p in [ROOT/'configs'/f'{name}.yaml', ROOT/'configs/done'/f'{name}.yaml'] if p.exists())
        params = load_parameters(config)
        group = []
        history = defaultdict(list)
        for log in sorted((directory / 'logs/selection').glob('selection.*.0.csv')):
            seed = int(log.name.split('.')[1])
            seed_history = {}
            with log.open() as handle:
                selected = []
                for row in csv.DictReader(handle):
                    generation = int(row['generation'])
                    if generation == GENERATION:
                        selected.append(row)
                    if args.counts and 0 <= generation <= GENERATION:
                        total = int(row['program_instruction_count'])
                        effective = int(row['effective_program_instruction_count'])
                        mutation = int(row['self_modification_only_instruction_count'])
                        if generation in seed_history or not 0 <= mutation <= effective <= total:
                            raise ValueError(f'Invalid instruction counts in {log} at {generation}')
                        seed_history[generation] = (total-effective, effective-mutation, mutation)
            checkpoint = directory / 'checkpoints' / f'cp.{GENERATION}.{seed}.0.rslt'
            reason = 'missing endpoint selection' if not selected else 'missing checkpoint' if not checkpoint.exists() else ''
            if len(selected) > 1:
                raise ValueError(f'Duplicate endpoint selection: {log}')
            audit = dict(environment=env, seed=seed, generation=GENERATION, included=not reason, reason=reason)
            coverage.append(audit)
            if reason:
                continue
            row = selected[0]
            teams, programs = read_checkpoint(checkpoint)
            team = int(row['team_id'])
            if team not in teams:
                raise ValueError(f'Selected team {team} missing from {checkpoint}')
            counts = np.zeros(4, dtype=int)
            # Match team::policyInstructions: visit teams once, count each membership.
            pending, visited = [team], set()
            while pending:
                tid = pending.pop()
                if tid in visited:
                    continue
                visited.add(tid)
                if tid not in teams:
                    raise ValueError(f'Missing reachable team {tid}: {checkpoint}')
                for pid in teams[tid]:
                    program = programs[pid]
                    raw = program['instructions']
                    instructions = [v for v in raw if INSTRUCTION_RE.fullmatch(v)]
                    flag = next((v for v in raw if v in ('SM0', 'SM1')), None)
                    sm = flag == 'SM1' if flag else bool(params.get('self_modifying', 0))
                    counts += classify(instructions, program['memory_slots'], definitions, params, sm)
                    if program['action'] >= 0:
                        pending.append(program['action'])
            total = int(counts.sum())
            actual = (total, total-int(counts[0]), int(counts[2]))
            expected = tuple(int(row[k]) for k in ['program_instruction_count', 'effective_program_instruction_count',
                                                   'self_modification_only_instruction_count'])
            if actual != expected:
                raise ValueError(f'Log mismatch {env} seed {seed}: reconstructed {actual}, logged {expected}')
            record = dict(environment=env, seed=seed, generation=GENERATION, team_id=team,
                          total=total, log_counts_match=True, checkpoint=str(checkpoint.relative_to(ROOT)))
            record.update({key+'_count': int(value) for key, value in zip(KEYS, counts)})
            record.update({key+'_fraction': float(value/total) for key, value in zip(KEYS, counts)})
            records.append(record)
            group.append(record)
            for generation, counts_at_generation in seed_history.items():
                history[generation].append(counts_at_generation)
        if not group:
            raise ValueError(f'No validated endpoints for {env}')
        summary = dict(environment=env, generation=GENERATION, n_seeds=len(group))
        unit = 'count' if args.counts else 'fraction'
        summary.update({f'{key}_{unit}': float(np.mean([r[f'{key}_{unit}'] for r in group])) for key in KEYS})
        summaries.append(summary)
        if args.counts:
            generations = sorted(history)
            trajectories.append((generations, np.array([np.mean(history[g], axis=0)
                                                         for g in generations])))
        print(title, 'validated seeds:', len(group), {k: round(summary[f'{k}_{unit}'], 3) for k in KEYS}, flush=True)
    if args.counts:
        plot_counts(output, tasks, summaries)
        plot_trajectories(output, tasks, summaries, trajectories)
        return
    write_csv(output, 'roles_by_seed.csv', records)
    write_csv(output, 'endpoint_summary.csv', summaries)
    write_csv(output, 'seed_coverage.csv', coverage)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#BBBBBB'})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.subplots_adjust(left=.18, right=.98, bottom=.23, top=.96)
    left = np.zeros(len(TASKS))
    for key, label, color in zip(KEYS, LABELS, COLORS):
        values = np.array([r[key+'_fraction'] for r in summaries])
        ax.barh(range(len(TASKS)), values, left=left, color=color, edgecolor='white', linewidth=1,
                label=label, height=.58)
        for y, (start, value) in enumerate(zip(left, values)):
            if value >= .02:
                ax.text(start+value/2, y, f'{value:.0%}', ha='center', va='center', fontsize=9)
        left += values
    ax.set(yticks=range(len(TASKS)), yticklabels=[f'{title} (n={s["n_seeds"]})' for (_, title), s in zip(TASKS, summaries)],
           xlim=(0, 1), xlabel='Instructions (%)', xticks=np.linspace(0, 1, 6))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(axis='y', length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5,.025),
               ncol=2, frameon=False, fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT/f'four_instruction_roles_generation_5000.{ext}', dpi=220, facecolor='white')
    plt.close(fig)
    (OUT/'README.md').write_text('''# Four disjoint structural instruction roles

Exact generation-5000 training checkpoints, paired with that seed's training-selected team in the selection log. Fractions are computed per selected policy and averaged equally across seeds. This is an endpoint comparison, not a reconstructed training trajectory.

Action-only = dependencies of action/bid outputs minus dependencies of mutation-rate outputs. Mutation-only = mutation dependencies minus action dependencies. Both = intersection. Structural introns = instructions outside their union. The four categories sum to 100%; displayed percentages are rounded independently. Shared instructions are counted once.

Uses the repository engine_effective_indices implementation of MarkIntrons (conservative structural dependencies, including fixed-point expansion and identical S6 decoy handling in both analyses). These categories describe structural dependencies, not measured causal effects or experimental neutrality. Each reconstructed policy is checked against all three logged counts: total, effective, mutation-only. Any mismatch aborts the analysis. See roles_by_seed.csv and seed_coverage.csv for provenance and exclusions.

Only endpoint checkpoints are available locally. Four-way trajectories cannot be inferred from the existing three-count selection logs. Original three-category figures remain separate.
''')


def plot_counts(output, tasks, summaries):
    fig, axes = plt.subplots(len(tasks), 1, sharex=True, figsize=(5.5, 5.5),
                             layout='constrained')
    for ax, (_, title), summary in zip(axes, tasks, summaries):
        ax.set_title(f'{title} (n={summary["n_seeds"]})', loc='left', fontsize=10)
        left = 0
        for key, label, color in zip(KEYS, LABELS, COLORS):
            value = summary[f'{key}_count']
            ax.barh(0, value, left=left, color=color, label=label, height=.55)
            left += value
        ax.set(yticks=[], ylim=(-.5, .5))
        ax.spines[['top', 'right', 'left']].set_visible(False)
    axes[-1].set(xlim=(0, None), xlabel='Mean instructions per best individual')
    fig.suptitle(f'Runtime-modified · Generation {GENERATION:,}', fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',
               ncol=2, frameon=False, fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'runtime_modified_instruction_roles.{ext}', dpi=220, facecolor='white')
    plt.close(fig)


def plot_trajectories(output, tasks, summaries, trajectories):
    fig, axes = plt.subplots(len(tasks), 1, sharex=True, sharey=True,
                             figsize=(5.5, 8.6), layout='constrained')
    for ax, (_, title), summary, (generations, means) in zip(axes, tasks, summaries, trajectories):
        ax.set_title(title, loc='left', fontsize=10)
        for values, label, color in zip(means.T, (LABELS[0], 'Action-only + shared', LABELS[2]),
                                        COLORS[:3]):
            ax.plot(generations, values, label=label, color=color, lw=1.4)
        for i in (1, 3):
            ax.scatter(GENERATION, summary[f'{KEYS[i]}_count'], color=COLORS[i],
                       edgecolor='.25', linewidth=.65, zorder=3, label=f'{LABELS[i]} at 5,000')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    axes[-1].set(xlim=(0, GENERATION * 1.025), ylim=(0, None), xlabel='Generation')
    fig.supylabel('Mean instructions per best individual')
    fig.suptitle('Runtime-modified', fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',
               ncol=2, frameon=False, fontsize=9)
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'runtime_modified_instruction_trajectories.{ext}',
                    dpi=220, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
