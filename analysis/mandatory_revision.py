"""Rebuild the four-step comparisons and generate auditable aggregate evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from audit_utils import environment, sha256
from reconstruct_wallet_experiments import (
    ACTIVITY, SNA, SEEDS, activity_features, build_wallet_index, evaluate,
    load_raw, pair_features, select_f1_threshold,
)


SHAPE = ['mean_inputs', 'max_inputs', 'mean_outputs', 'max_outputs']
LIFETIME = [f'lifetime_{name}' for name in SNA]
METRICS = ['ap', 'f1', 'precision', 'recall', 'roc_auc', 'brier', 'p_at_1pct']
FEATURES = {
    'activity': ACTIVITY,
    'activity_sna': ACTIVITY + SNA,
    'lifetime_counterparty': ACTIVITY + LIFETIME,
    'activity_shape': ACTIVITY + SHAPE,
    'activity_shape_sna': ACTIVITY + SHAPE + SNA,
}
CONTRASTS = {
    'counterparty_gain': ('activity', 'activity_sna'),
    'lifetime_minus_safe': ('activity_sna', 'lifetime_counterparty'),
    'counterparty_gain_with_shape': ('activity_shape', 'activity_shape_sna'),
}


def structural_activity(visible, inputs, outputs):
    tx_inputs = inputs.groupby('txId')['input_address'].nunique().rename('inputs')
    tx_outputs = outputs.groupby('txId')['output_address'].nunique().rename('outputs')
    sizes = pd.concat([tx_inputs, tx_outputs], axis=1).fillna(0)
    rows = visible[['address', 'txId']].drop_duplicates().join(sizes, on='txId', validate='many_to_one')
    return rows.groupby('address').agg(
        mean_inputs=('inputs', 'mean'), max_inputs=('inputs', 'max'),
        mean_outputs=('outputs', 'mean'), max_outputs=('outputs', 'max'),
    ).reset_index()


def reconstruct(data):
    tx_time, labels, inputs, outputs = load_raw(data)
    wallets, events = build_wallet_index(labels, inputs, outputs)
    incidents = events.merge(wallets[['address', 'cutoff']], on='address', validate='many_to_one')
    visible = incidents.loc[incidents['Time step'] <= incidents['cutoff']]
    activity = activity_features(wallets, events)
    safe, safe_pairs = pair_features(wallets, inputs, outputs)
    lifetime, lifetime_pairs = pair_features(wallets.assign(cutoff=int(tx_time['Time step'].max())), inputs, outputs)
    assert len(lifetime_pairs) >= len(safe_pairs)
    shape = structural_activity(visible, inputs, outputs)
    samples = (activity.merge(safe, on='address', validate='one_to_one')
               .merge(lifetime.rename(columns=dict(zip(SNA, LIFETIME))), on='address', validate='one_to_one')
               .merge(shape, on='address', validate='one_to_one'))
    samples[SNA + LIFETIME] = samples[SNA + LIFETIME].fillna(0)
    assert samples['address'].is_unique
    assert np.isfinite(samples[ACTIVITY + SNA + LIFETIME + SHAPE]).all().all()
    actual_counts = samples.groupby('split')['label'].agg(['size', 'sum']).to_dict('index')
    assert [actual_counts[s]['size'] for s in ('train', 'validation', 'test')] == [152613, 34217, 56053]
    assert actual_counts['test']['sum'] == 2155
    test = samples.loc[samples['split'].eq('test')]
    changed = np.any(test[SNA].to_numpy() != test[LIFETIME].to_numpy(), axis=1)
    late = incidents.loc[incidents['Time step'] > incidents['cutoff'], 'address'].unique()
    assert set(test.loc[changed, 'address']).issubset(set(late))
    # Verify that a post-cutoff transaction cannot change any safe feature family.
    last_step = int(tx_time['Time step'].max())
    probe = test.loc[test['cutoff'] < last_step, ['address', 'first_step', 'cutoff', 'split', 'label']].iloc[:1]
    assert len(probe) == 1
    address = probe['address'].iloc[0]
    txid = int(tx_time['txId'].max()) + 1
    new_in = pd.DataFrame({'input_address': [address], 'txId': [txid], 'Time step': [last_step]})
    new_out = pd.DataFrame({'output_address': ['post-cutoff-probe'], 'txId': [txid], 'Time step': [last_step]})
    added = new_in.rename(columns={'input_address': 'address'}).assign(direction='out')
    mutated_events = pd.concat([events, added], ignore_index=True)
    mutated_inputs = pd.concat([inputs, new_in], ignore_index=True)
    mutated_outputs = pd.concat([outputs, new_out], ignore_index=True)
    pd.testing.assert_frame_equal(activity_features(probe, events)[ACTIVITY], activity_features(probe, mutated_events)[ACTIVITY], check_dtype=False)
    pd.testing.assert_frame_equal(pair_features(probe, inputs, outputs)[0][SNA],
                                  pair_features(probe, mutated_inputs, mutated_outputs)[0][SNA], check_dtype=False)
    probe_visible = visible.loc[visible['address'].eq(address)]
    pd.testing.assert_frame_equal(structural_activity(probe_visible, inputs, outputs)[SHAPE],
                                  structural_activity(probe_visible, mutated_inputs, mutated_outputs)[SHAPE], check_dtype=False)
    metadata = {'cohorts': actual_counts, 'changed_test_wallets': int(changed.sum()),
                'post_cutoff_test_wallets': int(test['address'].isin(late).sum()), 'lifetime_endpoint': last_step,
                'post_cutoff_invariance': 'passed'}
    return samples, visible, incidents, metadata


def fit(samples, threads):
    train, validation, test = (samples.loc[samples['split'].eq(s)] for s in ('train', 'validation', 'test'))
    scale = (train['label'] == 0).sum() / (train['label'] == 1).sum()
    rows, all_scores = [], []
    for seed in SEEDS:
        for name, columns in FEATURES.items():
            xgb = XGBClassifier(n_estimators=350, max_depth=4, learning_rate=0.04,
                                subsample=0.9, colsample_bytree=0.9, min_child_weight=2,
                                reg_lambda=2, scale_pos_weight=scale, random_state=seed,
                                n_jobs=threads, tree_method='hist')
            learners = [('XGBoost', xgb)]
            if name in ('activity', 'activity_sna'):
                learners.append(('HGB', HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                 max_leaf_nodes=31, l2_regularization=0.1, random_state=seed,
                                 class_weight='balanced')))
            for learner, model in learners:
                model.fit(train[columns], train['label'])
                vs, ts = (model.predict_proba(part[columns])[:, 1] for part in (validation, test))
                threshold = select_f1_threshold(validation['label'].to_numpy(), vs)
                metrics = evaluate(test['label'].to_numpy(), ts, threshold)
                rows.append({'learner': learner, 'seed': seed, 'features': name, **metrics})
                for part, scores in ((validation, vs), (test, ts)):
                    all_scores.append(part[['address', 'label', 'split', 'first_step', 'cutoff']].assign(
                        learner=learner, seed=seed, features=name, score=scores, threshold=threshold))
                print(f'{learner} {name} seed {seed}: AP={metrics["ap"]:.6f}', flush=True)
    return pd.DataFrame(rows), pd.concat(all_scores, ignore_index=True)


def components(reference, visible):
    by_address = pd.Series(np.arange(len(reference)), index=reference['address'])
    shared = visible.loc[visible['address'].isin(by_address.index), ['address', 'txId']].drop_duplicates()
    shared['position'] = shared['address'].map(by_address)
    groups = shared.groupby('txId')['position']
    parent = np.arange(len(reference))
    sizes = np.ones(len(reference), dtype=int)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for positions in groups.unique():
        a = root(positions[0])
        for position in positions[1:]:
            b = root(position)
            if a == b:
                continue
            if sizes[a] < sizes[b]:
                a, b = b, a
            parent[b] = a
            sizes[a] += sizes[b]
    return np.unique([root(i) for i in range(len(reference))], return_inverse=True)[1]


def metric_function(y, score, threshold):
    order = np.argsort(-score, kind='mergesort')
    ordered_y = y[order]
    sorted_score = score[order]
    ties_end = np.r_[np.flatnonzero(sorted_score[1:] != sorted_score[:-1]), len(score) - 1]
    at_threshold = np.count_nonzero(sorted_score >= threshold)

    def metrics(weight):
        w = weight[order]
        total = np.cumsum(w)
        tp = np.cumsum(w * ordered_y)
        if not tp[-1]:
            return np.full(3, np.nan)
        totals, hits = total[ties_end], tp[ties_end]
        increments = np.diff(hits, prepend=0)
        ap = np.sum(increments * np.divide(hits, totals, out=np.zeros(len(hits)), where=totals > 0)) / tp[-1]
        f1 = 2 * tp[at_threshold - 1] / (total[at_threshold - 1] + tp[-1]) if at_threshold else 0
        k = int(np.ceil(0.01 * total[-1]))
        i = np.searchsorted(total, k, side='left')
        top_tp = (tp[i - 1] if i else 0) + (k - (total[i - 1] if i else 0)) * ordered_y[i]
        return np.array([ap, f1, top_tp / k])

    return metrics


def uncertainty(scores, visible, draws):
    seed42 = scores.loc[scores['split'].eq('test') & scores['learner'].eq('XGBoost') & scores['seed'].eq(42)]
    reference = seed42.loc[seed42['features'].eq('activity')]
    y = reference['label'].to_numpy()
    ids = components(reference, visible)
    counts = np.bincount(ids)
    positives = np.bincount(ids, weights=y)
    details = {'components': len(counts), 'positive_components': int(np.count_nonzero(positives)),
               'max_wallet_share': counts.max() / len(y), 'max_positive_share': positives.max() / y.sum()}
    use_components = (details['positive_components'] >= 20 and
                      max(details['max_wallet_share'], details['max_positive_share']) <= 0.5)
    details['method'] = 'component' if use_components else 'four-cutoff moving block sensitivity'
    funcs = {}
    for name in FEATURES:
        arm = seed42.loc[seed42['features'].eq(name)]
        assert np.array_equal(arm['address'], reference['address']) and np.array_equal(arm['label'], y)
        funcs[name] = metric_function(y, arm['score'].to_numpy(), arm['threshold'].iloc[0])
        expected = evaluate(y, arm['score'].to_numpy(), arm['threshold'].iloc[0])
        np.testing.assert_allclose(funcs[name](np.ones(len(y), dtype=int)), [expected[m] for m in ('ap', 'f1', 'p_at_1pct')])
    estimates = {name: [] for name in CONTRASTS}
    rng = np.random.default_rng(2026)
    bins = reference['cutoff'].to_numpy() - reference['cutoff'].min()
    assert np.array_equal(np.unique(bins), np.arange(9))
    for _ in range(draws):
        if use_components:
            multiplicity = np.bincount(rng.integers(len(counts), size=len(counts)), minlength=len(counts))[ids]
        else:
            blocks = (rng.integers(0, 6, size=(3, 1)) + np.arange(4)).ravel()[:9]
            multiplicity = np.bincount(blocks, minlength=9)[bins]
        metrics = {name: calc(multiplicity) for name, calc in funcs.items()}
        for name, (base, variant) in CONTRASTS.items():
            estimates[name].append(metrics[variant] - metrics[base])
    details['draws'] = draws
    result = []
    for name, samples in estimates.items():
        frame = pd.DataFrame(samples, columns=['ap', 'f1', 'p_at_1pct']).dropna()
        assert len(frame) >= 0.95 * draws
        base, variant = CONTRASTS[name]
        point = funcs[variant](np.ones(len(y), dtype=int)) - funcs[base](np.ones(len(y), dtype=int))
        for i, metric in enumerate(frame.columns):
            result.append({'contrast': name, 'metric': metric, 'point': point[i], 'lower': frame[metric].quantile(.025),
                           'upper': frame[metric].quantile(.975), 'valid_draws': len(frame)})
    return pd.DataFrame(result), details


def threshold_sensitivity(scores):
    relevant = scores.loc[scores['learner'].eq('XGBoost') & scores['features'].eq('activity_sna')]
    output = []
    for seed, rows in relevant.groupby('seed'):
        validation = rows.loc[rows['split'].eq('validation')]
        test = rows.loc[rows['split'].eq('test')]
        score = validation['score'].to_numpy()
        candidates = np.unique(score)
        if len(candidates) > 4000:
            candidates = np.quantile(score, np.linspace(0, 1, 4001))
        order = np.argsort(score)
        index = np.searchsorted(score[order], candidates, side='left')
        cum = np.r_[0, np.cumsum(validation['label'].to_numpy()[order])]
        f1 = 2 * (cum[-1] - cum[index]) / (cum[-1] + len(score) - index)
        best = candidates[f1.argmax()]
        assert best == validation['threshold'].iloc[0]
        for threshold in np.unique(candidates[f1 >= f1.max() - .01]):
            selected = test['score'].to_numpy() >= threshold
            y = test['label'].to_numpy()
            hits = int(y[selected].sum())
            alerts = int(selected.sum())
            output.append({'seed': seed, 'threshold': threshold, 'selected_in_validation': bool(threshold == best),
                           'test_alerts': alerts, 'precision': hits / alerts if alerts else 0.,
                           'recall': hits / y.sum(), 'f1': 2*hits / (alerts + y.sum())})
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    samples, visible, _, metadata = reconstruct(args.data)
    print(f'Reconstructed {len(samples):,} wallets, {metadata["changed_test_wallets"]:,} test rows change with full history', flush=True)
    with threadpool_limits(limits=args.threads):
        metrics, scores = fit(samples, args.threads)
    scores.to_parquet(args.output / 'bitcoin_scores.parquet', index=False)
    metrics.to_csv(args.output / 'bitcoin_metrics.csv', index=False)
    threshold_sensitivity(scores).to_csv(args.output / 'threshold_sensitivity.csv', index=False)
    intervals, diagnostics = uncertainty(scores, visible, args.draws)
    intervals.to_csv(args.output / 'paired_intervals.csv', index=False)
    metadata['uncertainty'] = diagnostics
    metadata['sources'] = {p.name: sha256(p) for p in sorted(args.data.glob('*.csv')) if p.is_file()}
    metadata['environment'] = environment()
    (args.output / 'bitcoin_manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
