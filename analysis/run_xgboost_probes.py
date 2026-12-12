"""Replay shared XGBoost rows under controlled process and estimator settings."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


THREAD_VARS = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']
PROFILES = {
    'bitcoin': [
        ('historical_recipe', -1, 0, (), True, False),
        ('current_recipe', 6, 6, tuple(THREAD_VARS), True, True),
        ('current_numpy_target', 6, 6, tuple(THREAD_VARS), False, False),
        ('only_estimator_six', 6, 0, (), False, False),
        ('only_openmp_six', -1, 0, ('OMP_NUM_THREADS',), False, False),
        ('default_estimator_six_env', -1, 0, tuple(THREAD_VARS), False, False),
    ],
    'ethereum': [
        ('historical_recipe', -1, 0, (), True, False),
        ('current_recipe', -1, 0, tuple(THREAD_VARS), True, False),
        ('only_openmp_six', -1, 0, ('OMP_NUM_THREADS',), False, False),
        ('only_blas_six', -1, 0, tuple(THREAD_VARS[1:]), False, False),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset', choices=PROFILES, required=True)
    args = parser.parse_args()
    script = Path(__file__).with_name('audit_reproduce.py')
    for profile, jobs, pool, variables, all_shared, series in PROFILES[args.dataset]:
        env = os.environ.copy()
        for variable in (*THREAD_VARS, 'OMP_DYNAMIC', 'OMP_THREAD_LIMIT'):
            env.pop(variable, None)
        env.update({variable: '6' for variable in variables})
        command = [sys.executable, '-u', str(script), 'probe', '--dataset', args.dataset, '--profile', profile,
                   '--jobs', str(jobs), '--pool', str(pool), '--data', str(args.inputs), '--out', str(args.out)]
        if all_shared:
            command.append('--all-shared')
        if series:
            command.append('--series-target')
        subprocess.run(command, env=env, check=True)


if __name__ == '__main__':
    main()
