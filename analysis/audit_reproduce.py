"""Reconstruct common inputs and isolate XGBoost thread settings on the same matrices."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits
from xgboost import XGBClassifier

from audit_utils import environment, sha256
from mandatory_revision import FEATURES, reconstruct
from reconstruct_wallet_experiments import (
    ACTIVITY, SNA, activity_features, build_wallet_index, evaluate, load_raw,
    pair_features, select_f1_threshold,
)


THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_DYNAMIC', 'OMP_THREAD_LIMIT')
KEY = ['address', 'label', 'split', 'first_step', 'cutoff']
SEEDS = (13, 42, 97)


def digest_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def digest_ids(frame, cols):
    return hashlib.sha256(frame[cols].to_csv(index=False, lineterminator='\n').encode()).hexdigest()


def prepare(data, out):
    current, _, _, metadata = reconstruct(data)
    _, labels, inputs, outputs = load_raw(data)
    wallets, events = build_wallet_index(labels, inputs, outputs)
    older_activity = activity_features(wallets, events)
    older_pair, _ = pair_features(wallets, inputs, outputs)
    historical = older_activity.merge(older_pair, on='address', how='left', validate='one_to_one')
    historical[SNA] = historical[SNA].fillna(0.0)
    pd.testing.assert_frame_equal(historical[KEY + ACTIVITY + SNA], current[KEY + ACTIVITY + SNA], check_exact=True)
    current.to_parquet(out / 'bitcoin_audit_inputs.parquet', index=False)
    metadata['ordered_input_digests'] = {
        split: {
            'identity_sha256': digest_ids(part, KEY), 'rows': len(part),
            'positives': int(part.label.sum()), 'shared_feature_values_sha256': digest_array(part[ACTIVITY + SNA].to_numpy()),
            'shared_feature_dtypes': {col: str(part[col].dtype) for col in ACTIVITY + SNA},
        }
        for split, part in current.groupby('split')
    }
    metadata['published_reconstruction_and_revision_common_matrices'] = 'exact'
    metadata['sources'] = {p.name: sha256(p) for p in sorted(data.glob('*.csv'))}
    (out / 'bitcoin_audit_inputs.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


def probe(args):
    sample = pd.read_parquet(args.data)
    train, validation, test = (sample.loc[sample.split.eq(role)] for role in ('train', 'validation', 'test'))
    pos_weight = float(train.label.eq(0).sum() / train.label.eq(1).sum())
    rows, score_records = [], {}
    key = ['address', 'label'] + (['first_step', 'cutoff'] if args.dataset == 'bitcoin'
                                   else ['first_timestamp', 'cutoff_timestamp'])
    feature_sets = ('activity', 'activity_sna') if args.all_shared else ('activity_sna',)
    seeds = SEEDS if args.all_shared else (97,)
    settings = {
        'n_estimators': 350, 'max_depth': 4, 'learning_rate': 0.04, 'subsample': 0.9,
        'colsample_bytree': 0.9, 'min_child_weight': 2, 'reg_lambda': 2,
        'scale_pos_weight': pos_weight, 'n_jobs': args.jobs, 'tree_method': 'hist',
    }
    context = threadpool_limits(limits=args.pool) if args.pool else nullcontext()
    with context:
        pool_info = threadpool_info()
        for seed in seeds:
            for name in feature_sets:
                model = XGBClassifier(**settings, random_state=seed)
                y = train.label if args.series_target else train.label.to_numpy()
                model.fit(train[FEATURES[name]], y)
                vs = model.predict_proba(validation[FEATURES[name]])[:, 1]
                ts = model.predict_proba(test[FEATURES[name]])[:, 1]
                threshold = select_f1_threshold(validation.label.to_numpy(), vs)
                cfg = json.loads(model.get_booster().save_config())['learner']['generic_param']
                predicted = ts >= threshold
                row = {'dataset': args.dataset, 'profile': args.profile, 'seed': seed, 'features': name,
                       **evaluate(test.label.to_numpy(), ts, threshold),
                       'validation_f1': evaluate(validation.label.to_numpy(), vs, threshold)['f1'],
                       'test_alerts': int(predicted.sum()), 'test_true_positives': int(test.label.to_numpy()[predicted].sum()),
                       'validation_score_sha256': digest_array(vs), 'test_score_sha256': digest_array(ts),
                       'effective_booster_nthread': cfg['nthread'], 'score_dtype': str(ts.dtype)}
                rows.append(row)
                score_records[f'validation_{seed}_{name}'] = vs
                score_records[f'test_{seed}_{name}'] = ts
                print(f"{args.dataset} {args.profile} {seed} {name} f1={row['f1']:.9f} AP={row['ap']:.9f}", flush=True)
    stem = args.out / f'{args.dataset}_{args.profile}'
    pd.DataFrame(rows).to_csv(stem.with_suffix('.csv'), index=False)
    np.savez_compressed(stem.with_suffix('.npz'), **score_records)
    info = {'environment': environment(), 'logical_processors': os.cpu_count(),
            'threads_environment': {variable: os.environ.get(variable) for variable in THREAD_ENV},
            'threadpools': [{k: v for k, v in item.items() if k != 'filepath'} for item in pool_info],
            'explicit_pool_limit': args.pool or None, 'estimator_parameters': settings,
            'target_container': 'pandas Series' if args.series_target else 'numpy array',
            'ordered_cohorts': {split: {'rows': len(part), 'positive': int(part.label.sum()),
                                         'sha256': digest_ids(part, key)}
                                for split, part in [('train', train), ('validation', validation), ('test', test)]}}
    stem.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    prep = actions.add_parser('prepare')
    prep.add_argument('--data', type=Path, required=True)
    prep.add_argument('--out', type=Path, required=True)
    check = actions.add_parser('probe')
    check.add_argument('--data', type=Path, required=True)
    check.add_argument('--out', type=Path, required=True)
    check.add_argument('--dataset', choices=('bitcoin', 'ethereum'), required=True)
    check.add_argument('--profile', required=True)
    check.add_argument('--jobs', type=int, required=True)
    check.add_argument('--pool', type=int, default=0)
    check.add_argument('--all-shared', action='store_true')
    check.add_argument('--series-target', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == 'prepare':
        prepare(args.data, args.out)
    else:
        probe(args)


if __name__ == '__main__':
    main()
